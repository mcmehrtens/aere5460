foreach(ex IN ITEMS ex1 ex2 ex3)
  add_executable(hw07_${ex} ${ex}.cpp)
  target_compile_definitions(
    hw07_${ex}
    PRIVATE
    HW_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"
  )
  target_link_libraries(hw07_${ex} PRIVATE num)
endforeach()

add_custom_target(hw07_run
                  COMMAND hw07_ex1
                  COMMAND hw07_ex2
                  COMMAND hw07_ex3
                  COMMAND uv run plot.py
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  USES_TERMINAL
)
add_dependencies(hw07_run hw07_ex1 hw07_ex2 hw07_ex3)
