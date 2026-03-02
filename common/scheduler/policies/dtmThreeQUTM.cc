#include "dtmThreeQUTM.h"
#include "simulator.h"
#include "config.hpp"
#include "magic_server.h"
#include "performance_model.h"

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <numeric>
#include <algorithm>
#include <cmath>
#include <vector>
#include <thread>
#include <string>
#include <utility>

using json = nlohmann::json;

namespace {

class CurlGlobalInit {
public:
    CurlGlobalInit() { curl_global_init(CURL_GLOBAL_ALL); }
    ~CurlGlobalInit() { curl_global_cleanup(); }
};

CurlGlobalInit g_curl_global_init;

size_t curlWriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    const size_t total_size = size * nmemb;
    auto* buffer = static_cast<std::string*>(userp);
    buffer->append(static_cast<char*>(contents), total_size);
    return total_size;
}

struct HttpResponse {
    long status_code{0};
    std::string body;
    CURLcode error_code{CURLE_OK};
};

HttpResponse postJson(const std::string& url, const std::string& payload, long timeout_ms) {
    HttpResponse response;
    CURL* curl = curl_easy_init();
    if (!curl) {
        response.error_code = CURLE_FAILED_INIT;
        return response;
    }

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curlWriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response.body);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    if (timeout_ms > 0) {
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms);
    }

    response.error_code = curl_easy_perform(curl);
    if (response.error_code == CURLE_OK) {
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response.status_code);
    }

    if (headers) {
        curl_slist_free_all(headers);
    }
    curl_easy_cleanup(curl);
    return response;
}

void postJsonAsync(std::string url, std::string payload) {
    std::thread([url = std::move(url), payload = std::move(payload)]() {
        postJson(url, payload, 0);
    }).detach();
}

} // namespace

// External memory access counters from dram_trace_collect.cc
#define MAX_NUM_OF_BANKS 128
extern UInt64 read_access_count_export[MAX_NUM_OF_BANKS];
extern UInt64 write_access_count_export[MAX_NUM_OF_BANKS];

ThreeQUTMManager* ThreeQUTMManager::instance = nullptr;

ThreeQUTMManager* ThreeQUTMManager::getInstance() {
    if (instance == nullptr) {
        instance = new ThreeQUTMManager();
    }
    return instance;
}

ThreeQUTMManager::ThreeQUTMManager() : m_is_first_step(true), m_initialized(false) {
    m_performanceCounters = nullptr;
    m_numberOfCores = 0;
    m_numberOfBanks = 0;
}

ThreeQUTMManager::~ThreeQUTMManager() {}

void ThreeQUTMManager::initialize(const PerformanceCounters* performanceCounters, 
                                   int numberOfCores,
                                   int numberOfBanks,
                                   int minFrequency,
                                   int maxFrequency,
                                   int frequencyStepSize) {
    if (m_initialized) return;

    m_performanceCounters = performanceCounters;
    m_numberOfCores = numberOfCores;
    m_numberOfBanks = numberOfBanks;

    // Store frequency parameters for quantization
    m_min_frequency = minFrequency;
    m_frequency_step_size = frequencyStepSize;

    m_server_url = Sim()->getCfg()->getString("scheduler/open/dtm/3qutm/server_url").c_str();
    m_thermal_threshold_Tcr = Sim()->getCfg()->getFloat("scheduler/open/dtm/3qutm/thermal_threshold_tcr");
    m_operate_temp_Top = Sim()->getCfg()->getFloat("scheduler/open/dtm/3qutm/operate_temp_top");
    m_ambient_temp_Tamb = Sim()->getCfg()->getFloat("scheduler/open/dtm/3qutm/ambient_temp_tamb");
    
    m_banksInX = Sim()->getCfg()->getInt("memory/banks_in_x");
    m_banksInY = Sim()->getCfg()->getInt("memory/banks_in_y");
    m_banksInZ = Sim()->getCfg()->getInt("memory/banks_in_z");

    m_dvfs_options.clear();
    for (int freq = minFrequency; freq <= maxFrequency; freq += frequencyStepSize) {
        m_dvfs_options.push_back(freq);
    }
    m_max_frequency = maxFrequency;

    m_next_frequencies.resize(m_numberOfCores, m_max_frequency);
    m_next_bank_modes.resize(m_numberOfBanks, 1); // 1 for Normal Power Mode (NPM)

    std::cout << "[3QUTM Manager] Initialized successfully. Server URL: " << m_server_url << std::endl;
    std::cout << "[3QUTM Manager] Cores: " << m_numberOfCores << ", Banks: " << m_numberOfBanks << ", DVFS Levels: " << m_dvfs_options.size() << std::endl;
    m_initialized = true;
}


void ThreeQUTMManager::make_decision() {
    if (!m_initialized) {
        std::cerr << "[3QUTM Manager] Error: make_decision() called before initialization." << std::endl;
        return;
    }

    json current_state_json;
    State current_state_obj;
    collect_state(current_state_json, current_state_obj);

    if (!m_is_first_step) {
        double reward = calculate_reward(m_last_state_obj, current_state_obj);
        json experience_payload = {
            {"state", m_last_state_json},
            {"action", m_last_action_json},
            {"reward", reward},
            {"next_state", current_state_json}
        };
        // Asynchronously send the last experience and trigger learning
        postJsonAsync(m_server_url + "/store_and_learn", experience_payload.dump());
    } else {
        m_is_first_step = false;
    }

    // Synchronously get the next action
    json action_payload = {{"state", current_state_json}};
    HttpResponse response = postJson(m_server_url + "/select_action", action_payload.dump(), 500);

    if (response.status_code == 200) {
        json response_json = json::parse(response.body);
        if (response_json.contains("action") && response_json["action"].is_array()) {
            json new_action = response_json["action"];
            apply_action(new_action);
            m_last_state_json = current_state_json;
            m_last_state_obj = current_state_obj;
            m_last_action_json = new_action;
        } else {
            std::cerr << "[3QUTM Manager] Error: Malformed action response. Applying failsafe." << std::endl;
            apply_failsafe_action();
        }
    } else {
        std::cerr << "[3QUTM Manager] Error: Failed to get action. Server response: " << response.status_code;
        if (response.error_code != CURLE_OK) {
            std::cerr << " (curl error: " << curl_easy_strerror(response.error_code) << ")";
        }
        if (!response.body.empty()) {
            std::cerr << " " << response.body;
        }
        std::cerr << ". Applying failsafe action." << std::endl;
        apply_failsafe_action();
    }
}

void ThreeQUTMManager::apply_failsafe_action() {
    std::fill(m_next_frequencies.begin(), m_next_frequencies.end(), m_dvfs_options[0]);
    std::fill(m_next_bank_modes.begin(), m_next_bank_modes.end(), 1); // 1 = NPM
}

void ThreeQUTMManager::collect_state(json& out_state_json, State& out_state_obj) {
    std::vector<float> state_vec;
    
    // -- Step 1: Populate the State struct with all raw and quantized data --
    out_state_obj.core_ipc.resize(m_numberOfCores);
    out_state_obj.core_utilization.resize(m_numberOfCores);
    out_state_obj.quantized_ipc_state.resize(m_numberOfCores);
    for (int i = 0; i < m_numberOfCores; ++i) {
        double cpi = m_performanceCounters->getCPIOfCore(i);
        double ipc = (cpi > 1e-9) ? (1.0 / cpi) : 0.0;
        out_state_obj.core_ipc[i] = ipc;
        out_state_obj.core_utilization[i] = m_performanceCounters->getUtilizationOfCore(i);
        out_state_obj.quantized_ipc_state[i] = quantize_ipc(ipc);
    }

    std::vector<float> core_temps(m_numberOfCores);
    for (int i = 0; i < m_numberOfCores; ++i) core_temps[i] = m_performanceCounters->getTemperatureOfCore(i);
    std::vector<float> bank_temps(m_numberOfBanks);
    for (int i = 0; i < m_numberOfBanks; ++i) bank_temps[i] = m_performanceCounters->getTemperatureOfBank(i);
    
    float core_peak_temp = core_temps.empty() ? m_ambient_temp_Tamb : *std::max_element(core_temps.begin(), core_temps.end());
    float mem_peak_temp = bank_temps.empty() ? m_ambient_temp_Tamb : *std::max_element(bank_temps.begin(), bank_temps.end());
    out_state_obj.peak_temp = std::max(core_peak_temp, mem_peak_temp);
    
    int banks_per_layer = (m_banksInZ > 0) ? m_numberOfBanks / m_banksInZ : 0;
    out_state_obj.hottest_layer_temp = m_ambient_temp_Tamb;
    if (banks_per_layer > 0) {
        float max_avg_temp = m_ambient_temp_Tamb;
        for (int l = 0; l < m_banksInZ; ++l) {
            double temp_sum = 0.0;
            for (int i = 0; i < banks_per_layer; ++i) {
                temp_sum += bank_temps[l * banks_per_layer + i];
            }
            float avg_temp = (banks_per_layer > 0) ? (float)(temp_sum / banks_per_layer) : m_ambient_temp_Tamb;
            max_avg_temp = std::max(max_avg_temp, avg_temp);
        }
        out_state_obj.hottest_layer_temp = max_avg_temp;
    }

    out_state_obj.total_power = 0.0;
    for (int i = 0; i < m_numberOfCores; ++i) {
        double core_power = m_performanceCounters->getPowerOfCore(i);
        if (core_power > 0) out_state_obj.total_power += core_power;
    }

    // --- Refactored MAC Quantization ---
    out_state_obj.bank_mac.resize(m_numberOfBanks);
    out_state_obj.quantized_mac_state.resize(m_numberOfBanks);

    // First pass: Collect all MACs and calculate sum
    long long total_mac = 0;
    for (int i = 0; i < m_numberOfBanks; ++i) {
        long long mac = static_cast<long long>(read_access_count_export[i] + write_access_count_export[i]);
        out_state_obj.bank_mac[i] = mac;
        total_mac += mac;
    }

    // Calculate average
    double average_mac = (m_numberOfBanks > 0) ? static_cast<double>(total_mac) / m_numberOfBanks : 0.0;

    // Second pass: Quantize based on the calculated average
    for (int i = 0; i < m_numberOfBanks; ++i) {
        out_state_obj.quantized_mac_state[i] = quantize_mac(out_state_obj.bank_mac[i], average_mac);
    }
    
    // -- Step 2: Assemble the state_vec in the correct order for Python --

    // 1. Quantized IPCs per core
    for (int val : out_state_obj.quantized_ipc_state) state_vec.push_back(static_cast<float>(val));
    
    // 2. Quantized Frequencies per core
    for (int i = 0; i < m_numberOfCores; ++i) {
        int current_freq = Sim()->getMagicServer()->getFrequency(i);
        // FIX: Convert raw frequency in MHz to its discrete index to match the paper's state definition (s^f).
        // The Python agent expects an integer index, not a float value in GHz.
        state_vec.push_back(static_cast<float>(quantize_frequency(current_freq)));
    }
    
    // 3. Quantized Utilizations per core
    for (double util : out_state_obj.core_utilization) state_vec.push_back(static_cast<float>(quantize_utilization(util)));
    
    // 4. System-wide features
    state_vec.push_back(out_state_obj.peak_temp);
    state_vec.push_back(out_state_obj.hottest_layer_temp);
    state_vec.push_back(out_state_obj.total_power);

    // 5. Quantized Memory Access Counts per bank
    for (int val : out_state_obj.quantized_mac_state) state_vec.push_back(static_cast<float>(val));
    
    out_state_json = state_vec;
}


double ThreeQUTMManager::calculate_reward(const State& s_t, const State& s_t_plus_1) {
    const double ZETA = 0.4, PHI = 0.25, VARPHI = 0.25, PHI_BIG = 0.1;

    // r0: Performance Reward
    double r0 = 0.0;
    if (s_t_plus_1.peak_temp > m_thermal_threshold_Tcr) {
        r0 = -5.0;
    } else {
        double total_throughput = 0.0;
        for (int i = 0; i < m_numberOfCores; ++i) {
            double freq_i = static_cast<double>(Sim()->getMagicServer()->getFrequency(i));
            total_throughput += (s_t_plus_1.core_ipc[i] * s_t_plus_1.core_utilization[i] * freq_i);
        }
        double avg_throughput = (m_numberOfCores > 0 && m_max_frequency > 0) ? (total_throughput / (m_numberOfCores * m_max_frequency)) : 0.0;
        r0 = (s_t_plus_1.hottest_layer_temp <= m_operate_temp_Top) ? 1.5 * avg_throughput : avg_throughput;
    }

    // r1: Thermal Reward
    double r1 = 0.0;
    if (s_t_plus_1.peak_temp > m_thermal_threshold_Tcr) {
        r1 = -5.0;
    } else {
        double temp_gap = m_ambient_temp_Tamb - s_t_plus_1.peak_temp;
        r1 = (s_t_plus_1.hottest_layer_temp <= m_operate_temp_Top) ? 2.0 * exp(temp_gap) : exp(temp_gap);
    }
    
    // r2: LPM Impact Reward
    double r2 = 0.0;
    int compute_intensive_cores = 0;
    for (int q_ipc : s_t_plus_1.quantized_ipc_state) if (q_ipc > 2) compute_intensive_cores++;
    std::vector<double> psi(5, 0.0);
    for(int q_mac : s_t_plus_1.quantized_mac_state) if (q_mac >= 0 && q_mac < 5) psi[q_mac]++;
    
    if (s_t_plus_1.peak_temp > m_thermal_threshold_Tcr) {
        r2 = -(1.0 / 10*(psi[0])) - (1.0 / 8*(psi[1])) - (1.0 / 6*(psi[2])) - (1.0 / 4*(psi[3])) - (1.0 / 2*(psi[4]));
    }
    else if (compute_intensive_cores > (m_numberOfCores - compute_intensive_cores)) { // Compute-bound case
        r2 = (1.0 / (psi[0])) + (1.0 / (psi[1])) + (1.0 / (psi[2])) + (1.0 / (psi[3])) + (1.0 / (psi[4]));
    } else { // Memory-bound case
        r2 = (1.0 / (2*psi[0])) + (1.0 / (4*psi[1])) + (1.0 / (6*psi[2])) + (1.0 / (8*psi[3])) + (1.0 / (10*psi[4]));
    }

    double power_term = (s_t_plus_1.total_power > 1e-9) ? (PHI_BIG / s_t_plus_1.total_power) : PHI_BIG / 1e-9;
    return (ZETA * r0) + (PHI * r1) + (VARPHI * r2) + power_term;
}

void ThreeQUTMManager::apply_action(const json& action) {
    auto action_indices = action.get<std::vector<int>>();

    if (action_indices.size() != static_cast<size_t>(m_numberOfCores + 1)) {
        std::cerr << "[3QUTM Manager] Error: Received action with incorrect size. Expected " 
                  << m_numberOfCores + 1 << ", got " << action_indices.size() << ". Applying failsafe." << std::endl;
        apply_failsafe_action();
        return;
    }

    // Apply DVFS actions for each core
    for (int i = 0; i < m_numberOfCores; ++i) {
        int dvfs_index = action_indices[i];
        m_next_frequencies[i] = (dvfs_index >= 0 && static_cast<size_t>(dvfs_index) < m_dvfs_options.size()) 
                                ? m_dvfs_options[dvfs_index] 
                                : m_dvfs_options[0];
    }

    // Apply LPM action for memory banks
    std::fill(m_next_bank_modes.begin(), m_next_bank_modes.end(), 1); // Reset all to NPM (1)
    int lpm_action_index = action_indices[m_numberOfCores];
    
    // Action a^LPM_0: Put hottest bank and its neighbors in LPM
    if (lpm_action_index == 0) {
        // Find hottest bank
        int hottest_bank_id = 0;
        float max_temp = -999.0f;
        for (int i = 0; i < m_numberOfBanks; ++i) {
            float temp = m_performanceCounters->getTemperatureOfBank(i);
            if (temp > max_temp) {
                max_temp = temp;
                hottest_bank_id = i;
            }
        }
        
        m_next_bank_modes[hottest_bank_id] = 0;
        auto coords = getBankCoords(hottest_bank_id);
        int x = coords[0], y = coords[1], z = coords[2];
        if (x > 0) m_next_bank_modes[getBankId(x-1, y, z)] = 0;
        if (x < m_banksInX-1) m_next_bank_modes[getBankId(x+1, y, z)] = 0;
        if (y > 0) m_next_bank_modes[getBankId(x, y-1, z)] = 0;
        if (y < m_banksInY-1) m_next_bank_modes[getBankId(x, y+1, z)] = 0;
        if (z > 0) m_next_bank_modes[getBankId(x, y, z-1)] = 0;
        if (z < m_banksInZ-1) m_next_bank_modes[getBankId(x, y, z+1)] = 0;
    // Action a^LPM_1: Put all banks in hottest layer in LPM
    } else if (lpm_action_index == 1) {
        // Find hottest layer by iterating through them
        float max_avg_temp = -999.0f;
        int hottest_layer = 0;
        int banks_per_layer = m_numberOfBanks / m_banksInZ;
        
        for(int l=0; l < m_banksInZ; ++l) {
            double temp_sum = 0.0;
            for(int i=0; i<banks_per_layer; ++i) {
                int bank_id = l * banks_per_layer + i;
                temp_sum += m_performanceCounters->getTemperatureOfBank(bank_id);
            }
            float avg_temp = temp_sum / banks_per_layer;
            if (avg_temp > max_avg_temp) {
                max_avg_temp = avg_temp;
                hottest_layer = l;
            }
        }
        for(int i=0; i < banks_per_layer; ++i) m_next_bank_modes[hottest_layer * banks_per_layer + i] = 0;
    // Actions a^LPM_2-24
    } else {
        int mac_target = -1;
        int count_target = 0;
             if (lpm_action_index <= 6)  { mac_target = 0; const int counts[] = {1,2,4,8,16}; count_target = counts[lpm_action_index-2]; }
        else if (lpm_action_index <= 10) { mac_target = 1; const int counts[] = {1,2,4,8}; count_target = counts[lpm_action_index-7]; }
        else if (lpm_action_index <= 14) { mac_target = 2; const int counts[] = {1,2,4,8}; count_target = counts[lpm_action_index-11]; }
        else if (lpm_action_index <= 19) { mac_target = 3; const int counts[] = {1,2,4,8,16}; count_target = counts[lpm_action_index-15]; }
        else if (lpm_action_index <= 24) { mac_target = 4; const int counts[] = {1,2,4,8,16}; count_target = counts[lpm_action_index-20]; }

        if (mac_target != -1) {
            std::vector<int> candidate_banks;
            // The paper specifies actions target banks in the first 6 layers.
            int banks_to_check = (m_numberOfBanks / m_banksInZ) * std::min(6, m_banksInZ);
            for(int i = 0; i < banks_to_check; ++i) {
                // Use the quantized MAC state from the current iteration
                long long mac = read_access_count_export[i] + write_access_count_export[i];
                if(current_state.quantized_mac_state[i] == mac_target) candidate_banks.push_back(i);
            }
            // Apply LPM to the selected number of candidate banks
            for(int i = 0; i < std::min((int)candidate_banks.size(), count_target); ++i) {
                m_next_bank_modes[candidate_banks[i]] = 0;
            }
        }
    }
}

std::vector<int> ThreeQUTMManager::getBankCoords(int bankId) {
    if (m_banksInX <= 0 || m_banksInY <= 0) return {0,0,0};
    int banks_per_layer = m_banksInX * m_banksInY;
    int z = bankId / banks_per_layer;
    int rem = bankId % banks_per_layer;
    int y = rem / m_banksInX;
    int x = rem % m_banksInX;
    return {x, y, z};
}

int ThreeQUTMManager::getBankId(int x, int y, int z) {
    if (m_banksInX <= 0 || m_banksInY <= 0) return 0;
    return z * (m_banksInX * m_banksInY) + y * m_banksInX + x;
}


int ThreeQUTMManager::quantize_ipc(double ipc) {
    // This provides a much richer signal to the agent, allowing it to
    // distinguish between different levels of core activity. It approximates
    // the result of the K-means clustering mentioned in the paper.
    if (ipc < 0.2) return 0;      // Very low activity / stalled
    if (ipc < 0.5) return 1;      // Low activity
    if (ipc < 0.8) return 2;      // Medium activity
    if (ipc < 1.1) return 3;      // High activity
    return 4;                    // Very High activity (rare)
}

int ThreeQUTMManager::quantize_utilization(double util) {
    if (util < 0.1) return 0; if (util < 0.2) return 1; if (util < 0.4) return 2;
    if (util < 0.6) return 3; if (util < 0.8) return 4; if (util < 0.9) return 5;
    return 6;
}
int ThreeQUTMManager::quantize_mac(long long mac, double average_mac) {
    // Handle division by zero or all-idle case
    if (average_mac < 1.0) { // Use 1.0 as a practical floor
        return 0; // If average is 0 or near 0, all macs are 0
    }

    double ratio = static_cast<double>(mac) / average_mac;

    if (ratio < 0.1) return 0;  // Very low activity (< 10% of avg)
    if (ratio < 0.5) return 1;  // Low activity (10% - 50% of avg)
    if (ratio < 1.5) return 2;  // Normal activity (50% - 150% of avg)
    if (ratio < 3.0) return 3;  // High activity (1.5x - 3x avg)
    return 4;                   // Very high activity (>= 3x avg)
}

// This function is now used to correctly format the state vector for the Python agent.
// It maps a frequency in MHz to its discrete index in the DVFS options list.
int ThreeQUTMManager::quantize_frequency(int freq) {
    if (m_frequency_step_size <= 0) return 0;
    int index = (freq - m_min_frequency) / m_frequency_step_size;
    // Clamp the index to be within the valid range [0, num_options-1]
    index = std::max(0, index);
    index = std::min(static_cast<int>(m_dvfs_options.size() - 1), index);
    return index;
}

const std::vector<int>& ThreeQUTMManager::getNextFrequencies() const {
    return m_next_frequencies;
}

std::map<int, int> ThreeQUTMManager::getNextBankModes() const {
    std::map<int, int> bank_modes_map;
    for(size_t i = 0; i < m_next_bank_modes.size(); ++i) {
        bank_modes_map[i] = m_next_bank_modes[i];
    }
    return bank_modes_map;
}

DVFSThreeQUTM::DVFSThreeQUTM(const PerformanceCounters* performanceCounters, 
                             int numberOfCores, int numberOfBanks, int minFrequency,
                             int maxFrequency, int frequencyStepSize) {
    ThreeQUTMManager::getInstance()->initialize(
        performanceCounters, numberOfCores, numberOfBanks,
        minFrequency, maxFrequency, frequencyStepSize);
}

std::vector<int> DVFSThreeQUTM::getFrequencies(const std::vector<int>& /*oldFrequencies*/, const std::vector<bool>& /*activeCores*/) {
    return ThreeQUTMManager::getInstance()->getNextFrequencies();
}

DramThreeQUTM::DramThreeQUTM(const PerformanceCounters* performanceCounters, int numberOfBanks) {
    if (!ThreeQUTMManager::getInstance()->isInitialized()) {
        std::cerr << "[DramThreeQUTM] ERROR: Manager not initialized! DVFSThreeQUTM must be created first." << std::endl;
    }
}

std::map<int, int> DramThreeQUTM::getNewBankModes(std::map<int, int> /*old_bank_modes*/) {
    return ThreeQUTMManager::getInstance()->getNextBankModes();
}