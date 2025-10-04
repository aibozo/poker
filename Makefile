NATIVE_BUILD_DIR ?= build/native
BUILD_TYPE ?= Release
CMAKE ?= cmake
CTEST ?= ctest

.PHONY: native-configure native-build native-clean native-test

native-configure:
	$(CMAKE) -S native -B $(NATIVE_BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

native-build: native-configure
	$(CMAKE) --build $(NATIVE_BUILD_DIR) --config $(BUILD_TYPE)

native-test: native-build
	$(NATIVE_BUILD_DIR)/mccfr_placeholder_test
	$(NATIVE_BUILD_DIR)/mccfr_lmdb_cache_test
	$(NATIVE_BUILD_DIR)/mccfr_batched_traversal_placeholder_test
	$(NATIVE_BUILD_DIR)/mccfr_batched_traversal_parity_test
	$(NATIVE_BUILD_DIR)/mccfr_batched_traversal_determinism_test
	$(NATIVE_BUILD_DIR)/mccfr_infoset_serializer_test

native-clean:
	rm -rf $(NATIVE_BUILD_DIR)
