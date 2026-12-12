cmake_minimum_required(VERSION 3.24)
project(lamina_snake_plugin LANGUAGES C)

find_package(SDL3 3.2 REQUIRED CONFIG COMPONENTS SDL3-shared)

add_library(snake_sdl SHARED snake_sdl.c)
target_compile_features(snake_sdl PRIVATE c_std_11)
target_link_libraries(snake_sdl PRIVATE SDL3::SDL3-shared)

if(WIN32)
    set_target_properties(snake_sdl PROPERTIES PREFIX "")
    add_custom_command(TARGET snake_sdl POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:SDL3::SDL3-shared>"
            "$<TARGET_FILE_DIR:snake_sdl>"
        VERBATIM)
endif()
