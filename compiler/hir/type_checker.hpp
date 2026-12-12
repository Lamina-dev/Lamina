#pragma once
#include <optional>
#include <unordered_map>

#include "../ast/ast.hpp"

namespace lmx::hir {

using HirNode = ASTNode;

struct ResolvedModule {
    std::string source_path;
    std::string binding_name;
    std::shared_ptr<ModuleType> type;
};

struct ModuleRequest {
    std::string name;
    std::string importer;
    size_t line;
    size_t col;
};

class ModuleResolver {
public:
    virtual ~ModuleResolver() = default;
    virtual std::optional<ResolvedModule> resolve_module(
        const ModuleRequest& request) noexcept = 0;
};

class TypeCkContext {
    ModuleResolver* module_resolver;
    std::vector<Scope> scope_stack;

    std::vector<Scope::Var> global_scope;
    std::unordered_map<std::string, TypeDeclNode*> adt_types;
    std::unordered_map<std::string, std::pair<TypeDeclNode*, AdtConstructorDecl*>> adt_constructors;
    UnitSystem unit_system;
    const std::vector<std::string>* template_parameters{nullptr};
    size_t binding_counter{0};


    std::optional<Scope::Var *> find_var(const std::string &name) noexcept;

    std::optional<Scope::Var *> find_global(const std::string &name) noexcept;
    std::shared_ptr<ModuleType> find_module_type(const std::string& name) noexcept;
    std::shared_ptr<Type> resolve_type(const std::shared_ptr<Type>& type);
    bool is_equality_comparable(const std::shared_ptr<Type>& type) noexcept;
    bool check_writable_path(const ExprNode* expr) noexcept;
    TypeDeclNode* find_module_adt(ModuleType* module, const std::string& name) noexcept;
    std::pair<TypeDeclNode*, AdtConstructorDecl*> find_module_constructor(
        ModuleType* module, const std::string& name) noexcept;

    static void new_var(std::string name, std::shared_ptr<Type> type, Scope *scope, bool is_mut = false) noexcept;
    void new_cur_scope_var(std::string name, std::shared_ptr<Type> type, bool is_mut = false) noexcept;
    void new_global_var(std::string name, std::shared_ptr<Type> type, bool is_mut = false,
                        std::string symbol = {}, bool is_export = true) noexcept;

    std::vector<Scope::Var> &get_global() noexcept;

    [[nodiscard]] bool is_global_scope() const noexcept;
public:
    explicit TypeCkContext(ModuleResolver* module_resolver = nullptr);

    std::vector<Scope::Var> check_module(const std::shared_ptr<Module> &mod);

    void check_expr(std::shared_ptr<ExprNode> &expr);

    void check_stmt(std::shared_ptr<StmtNode> &stmt);

    std::shared_ptr<Type> inference_type(ExprNode *type);
};

}
