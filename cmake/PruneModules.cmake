cmake_minimum_required(VERSION 3.26)

if(NOT IS_DIRECTORY "${OUTPUT}")
    return()
endif()

# Incremental copies leave removed modules importable in the runtime tree.
file(GLOB_RECURSE modules RELATIVE "${OUTPUT}" "${OUTPUT}/*.lm")
foreach(module IN LISTS modules)
    if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/../modules/std/${module}")
        file(REMOVE "${OUTPUT}/${module}")
    endif()
endforeach()
