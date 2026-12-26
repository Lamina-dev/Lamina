/** @file
 * Lamina C 接口
 */

#pragma once
#if defined(_MSC_VER)
#error "MSVC is not supported, use clang-cl or other compilers in Windows"
#endif
#ifdef LMX_DLL
    #if defined(_WIN32) || defined(_WIN64)
        #ifdef LMX_BUILD
            #define LM_API __declspec(dllexport)
        #else
            #define LM_API __declspec(dllimport)
        #endif
    #else
        #define LM_API __attribute__((visibility("default")))
    #endif
#else
    #define LM_API
#endif

#define LMX_MAGIC_NUM   ((uint32_t)0x434D4C00)
#define LMX_VERSION     ((uint32_t)0x00000008)

#define LMX_INLINE __attribute__((always_inline)) inline
#if __cplusplus

extern "C" {
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <stddef.h>

#define LM_CALL

struct LmLinkedNode;
typedef struct LmLinkedNode LmLinkedNode;
struct LmLinkedNode {
    void* ptr;
    LmLinkedNode* last;
};

struct LaminaVM;
typedef struct LaminaVM LaminaVM;
struct LmState {
    LmLinkedNode* n;
    LaminaVM* vm;
};
typedef struct LmState LmState;

LM_API extern LmState global_state;

LM_API LmState* lmx_newState();
LM_API void lmx_deleteState(const LmState* state);


struct LmValue;
typedef struct LmValue LmValue;

typedef enum LmStatus {
    LM_STATUS_OK = 0,
    LM_STATUS_INVALID_ARGUMENT = 1,
    LM_STATUS_DOMAIN_ERROR = 2,
    LM_STATUS_INCONCLUSIVE = 3,
    LM_STATUS_NUMERICAL_FAILURE = 4,
    LM_STATUS_RESOURCE_LIMIT = 5,
    LM_STATUS_INTERNAL_ERROR = 6,
    LM_STATUS_PARSE_ERROR = 7,
    LM_STATUS_UNBOUND_SYMBOL = 8,
    LM_STATUS_DIMENSION_MISMATCH = 9,
    LM_STATUS_UNIT_INVALID = 10,
    LM_STATUS_UNIT_STRIP_TYPE_MISMATCH = 11,
    LM_STATUS_SET_ELEMENT_TYPE_MISMATCH = 12,
    LM_STATUS_SET_OPERAND_TYPE_MISMATCH = 13,
    LM_STATUS_SET_ELEMENT_NOT_HASHABLE = 14,
    LM_STATUS_UNSUPPORTED_EXPRESSION = 15,
    LM_STATUS_CANCELLED = 16,
    LM_STATUS_SINGULAR_MATRIX = 17,
    LM_STATUS_NOT_POSITIVE_DEFINITE = 18,
    LM_STATUS_CONVERGENCE_FAILURE = 19,
    LM_STATUS_INDEX_OUT_OF_BOUNDS = 20,
    LM_STATUS_EMPTY_INPUT = 21,
    LM_STATUS_CALLBACK_FAILURE = 22,
    LM_STATUS_CONFLICTING_RULES = 23,
    LM_STATUS_INVALID_PATTERN_VARIABLES = 24,
    LM_STATUS_ALLOCATION_FAILURE = 25,
    LM_STATUS_NUMERICAL_RANGE = 26
} LmStatus;

/** @name 数学值
 * 原生函数在调用期间借用参数。跨调用保存值时用 lmx_valueCopy() 取得副本。
 * 调用方用 lmx_valueRelease() 释放 `LmValue**` 接收的句柄，或将其作为返回值交给虚拟机。
 * 数值转换失败时，输出参数保持原值。
 * @{
 */
LM_API LmStatus LM_CALL lmx_valueCopy(const LmValue* value, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueFromInt64(int64_t value, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueFromDouble(double value, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueParseNum(const char* text, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueToInt64(const LmValue* value, int64_t* out);
LM_API LmStatus LM_CALL lmx_valueToDouble(const LmValue* value, double* out);
LM_API void LM_CALL lmx_valueRelease(LmValue* value);
LM_API LmStatus LM_CALL lmx_valueError(
    LmStatus status, const char* operation, const char* message, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueSize(const LmValue* value, size_t* out);
LM_API LmStatus LM_CALL lmx_valueAt(const LmValue* value, size_t index, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueMatrixShape(
    const LmValue* value, size_t* rows, size_t* cols);
LM_API LmStatus LM_CALL lmx_valueMatrixAt(
    const LmValue* value, size_t row, size_t col, LmValue** out);
LM_API LmStatus LM_CALL lmx_valueTableGet(
    const LmValue* value, const char* key, LmValue** out);
/** @} */

typedef int64_t LmInt;

struct LmModule;
typedef struct LmModule LmModule;

/** 编译字符串 `code`，以 `name` 作为模块名。失败时返回 NULL。 */
LM_API LmModule* LM_CALL lmx_doString(LmState* state, const char* code, const char* name);

/** 从文件 `name` 加载模块。`is_main_module` 指定主入口。失败时返回 NULL。 */
LM_API LmModule* LM_CALL lmx_doFile(LmState* state, const char* name, bool is_main_module);

LM_API bool LM_CALL lmx_moduleToFile(LmState* state, LmModule* module, const char* name);

LM_API LaminaVM* LM_CALL lmx_newLaminaVM(LmState* state, int argc, char** argv);

LM_API int LM_CALL lmx_vmRunModule(LmState* state, LaminaVM* vm, LmModule* module);

LM_API void LM_CALL lmx_vmEval(LmState* state, LaminaVM* vm, LmValue* result, const char* code);

#if __cplusplus
}
#endif
