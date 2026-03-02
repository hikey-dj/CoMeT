#ifndef __DTM_THREE_Q_UTM_H
#define __DTM_THREE_Q_UTM_H

#include "dvfspolicy.h"
#include "drampolicy.h"
#include "performance_counters.h"
#include "subsecond_time.h"

#include <vector>
#include <map>
#include <string>

#include <nlohmann/json.hpp>

// -- Forward Declarations --
class ThreeQUTMManager;
class DVFSThreeQUTM;
class DramThreeQUTM;

// Helper struct to hold full state information for reward calculation
struct State {
    std::vector<double> core_ipc;
    std::vector<double> core_utilization;
    float peak_temp;
    float hottest_layer_temp;
    double total_power;
    std::vector<long long> bank_mac;
    std::vector<int> quantized_ipc_state;
    std::vector<int> quantized_mac_state;
};

// ############################################################################
// ## 1. 3QUTM Manager (Singleton)
// ############################################################################
class ThreeQUTMManager {
public:
    static ThreeQUTMManager* getInstance();
    
    void initialize(const PerformanceCounters* performanceCounters,
                   int numberOfCores,
                   int numberOfBanks,
                   int minFrequency,
                   int maxFrequency,
                   int frequencyStepSize);
    void make_decision();

    // Getters for the policies to retrieve the decided actions
    const std::vector<int>& getNextFrequencies() const;
    std::map<int, int> getNextBankModes() const;
    bool isInitialized() const { return m_initialized; }

private:
    ThreeQUTMManager();
    ~ThreeQUTMManager();
    ThreeQUTMManager(const ThreeQUTMManager&) = delete;
    ThreeQUTMManager& operator=(const ThreeQUTMManager&) = delete;

    // Helper methods
    void collect_state(nlohmann::json& out_state_vec, State& out_state_obj);
    double calculate_reward(const State& s_t, const State& s_t_plus_1);
    void apply_action(const nlohmann::json& action);
    void apply_failsafe_action();
    
    // Quantization functions
    int quantize_ipc(double ipc);
    int quantize_utilization(double util);
    int quantize_mac(long long mac, double average_mac);
    int quantize_frequency(int freq);

    // Geometry helpers
    std::vector<int> getBankCoords(int bankId);
    int getBankId(int x, int y, int z);

    // Pointers to simulator components
    const PerformanceCounters *m_performanceCounters;
    int m_numberOfCores;
    int m_numberOfBanks;

    // Agent state
    nlohmann::json m_last_state_json;
    State m_last_state_obj;
    nlohmann::json m_last_action_json;
    bool m_is_first_step;
    bool m_initialized;

    // Actions decided by the agent
    std::vector<int> m_next_frequencies;
    std::vector<int> m_next_bank_modes;

    // Configuration
    std::string m_server_url;
    float m_thermal_threshold_Tcr;
    float m_operate_temp_Top;
    float m_ambient_temp_Tamb;
    int m_max_frequency;
    std::vector<int> m_dvfs_options;
    int m_banksInX, m_banksInY, m_banksInZ;
    int m_min_frequency;
    int m_frequency_step_size;


    // Singleton instance
    static ThreeQUTMManager* instance;
};

// ############################################################################
// ## 2. 3QUTM DVFS Policy
// ############################################################################
class DVFSThreeQUTM : public DVFSPolicy {
public:
    DVFSThreeQUTM(const PerformanceCounters *performanceCounters, 
                  int numberOfCores,
                  int numberOfBanks,
                  int minFrequency,
                  int maxFrequency,
                  int frequencyStepSize);
    virtual std::vector<int> getFrequencies(const std::vector<int> &oldFrequencies, const std::vector<bool> &activeCores) override;
};

// ############################################################################
// ## 3. 3QUTM DRAM Policy
// ############################################################################
class DramThreeQUTM : public DramPolicy {
public:
    DramThreeQUTM(const PerformanceCounters *performanceCounters, int numberOfBanks);
    virtual std::map<int, int> getNewBankModes(std::map<int, int> old_bank_modes) override;
};

#endif // __DTM_THREE_Q_UTM_H