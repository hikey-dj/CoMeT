##---------------IMPORTANT--------------------
## SET SCHEDULER/TYPE TO `pinned` IN BASE.CFG FILE BEFORE RUNNING THIS MAKE FILE

SNIPER_ROOT = ../..
SPLASH_ROOT = $(SNIPER_ROOT)/benchmarks/splash2/splash2/codes
BARNES_ROOT = $(SPLASH_ROOT)/apps/barnes
BARNES_BIN = $(BARNES_ROOT)/BARNES

run:
	$(SNIPER_ROOT)/run-sniper \
		-n 16 \
		-c gainestown_2_5D_16core \
		-s memTherm_core \
		-g --traceinput/benchmarks=splash2-barnes-native-16 \
		-- $(BARNES_BIN) < $(BARNES_ROOT)/input

# --- Cleanup ---
# Remove everything except makefile
clean:
	find . -mindepth 1 ! -name 'makefile' -delete