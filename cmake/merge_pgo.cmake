file(GLOB _profraw_files "${PGO_DIR}/*.profraw")
if(NOT _profraw_files)
    message(FATAL_ERROR "No .profraw files found in '${PGO_DIR}'. Run pgo_train first.")
endif()

execute_process(
    COMMAND "${LLVM_PROFDATA}" merge -output=${PGO_DIR}/merged.profdata ${_profraw_files}
    RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "llvm-profdata merge failed with exit code ${_rc}")
endif()
