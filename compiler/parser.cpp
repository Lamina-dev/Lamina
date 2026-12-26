
#include "parser.hpp"

#include <filesystem>
#include <algorithm>
#include <charconv>
#include <cstdint>

#include "error.hpp"
#include "../bridge/adt_types.hpp"

namespace lmx {


std::shared_ptr<Module> cur_module = nullptr;

static BinaryNode::Op token_to_binary_op(const TokenType type) {
    switch (type) {
    case TokenType::KW_OR: return BinaryNode::Op::Or;
    case TokenType::KW_AND: return BinaryNode::Op::And;
    case TokenType::KW_IN: return BinaryNode::Op::In;
    case TokenType::KW_SUBSET: return BinaryNode::Op::Subset;
    case TokenType::BAR: return BinaryNode::Op::SetUnion;
    case TokenType::AMP: return BinaryNode::Op::SetIntersection;
    case TokenType::KW_XOR: return BinaryNode::Op::SetSymmetricDifference;
    case TokenType::DOUBLE_ARROW: return BinaryNode::Op::Bind;
    case TokenType::EQ: return BinaryNode::Op::Eq;
    case TokenType::EQUIVALENT: return BinaryNode::Op::Equivalent;
    case TokenType::NE: return BinaryNode::Op::Ne;
    case TokenType::GT: return BinaryNode::Op::Gt;
    case TokenType::LT: return BinaryNode::Op::Lt;
    case TokenType::LE: return BinaryNode::Op::Le;
    case TokenType::GE: return BinaryNode::Op::Ge;
    case TokenType::OPER_PLUS: return BinaryNode::Op::Add;
    case TokenType::OPER_MINUS: return BinaryNode::Op::Sub;
    case TokenType::OPER_MUL: return BinaryNode::Op::Mul;
    case TokenType::OPER_DIV: return BinaryNode::Op::Div;
    case TokenType::OPER_MOD: return BinaryNode::Op::Mod;
    case TokenType::OPER_POW: return BinaryNode::Op::Pow;
    case TokenType::OPER_LDIV: return BinaryNode::Op::LeftDiv;
    case TokenType::DOT_PLUS: return BinaryNode::Op::DotAdd;
    case TokenType::DOT_MINUS: return BinaryNode::Op::DotSub;
    case TokenType::DOT_MUL: return BinaryNode::Op::DotMul;
    case TokenType::DOT_DIV: return BinaryNode::Op::DotDiv;
    case TokenType::DOT_POW: return BinaryNode::Op::DotPow;
    default: std::unreachable();
    }
}

static bool is_primary_start(const TokenType type) noexcept {
    switch (type) {
    case TokenType::NUM_LITERAL:
    case TokenType::STRING_LITERAL:
    case TokenType::TRUE_LITERAL:
    case TokenType::FALSE_LITERAL:
    case TokenType::IDENTIFIER:
    case TokenType::LPAREN:
        return true;
    default:
        return false;
    }
}

Parser::Parser(std::vector<Token> &tokens) noexcept : tokens(tokens) {}

std::shared_ptr<StmtNode> Parser::parse_stmt(const std::vector<Token> &t) noexcept {
    this->reset(t);
    return parse_stmt();
}

#define advance() \
    do {\
    if (pos >= tokens.size()) return nullptr;\
    pos++;\
    } while(0)


void Parser::reset(const std::vector<Token> &new_tokens) noexcept {
    pos = 0;
    frame_count = 0;
    tokens = new_tokens;
}

bool Parser::consume(const TokenType token_type, const std::string& tk) noexcept {
    if (pos >= tokens.size()) return false;
    if (match(token_type)) {
        pos++;
        return true;
    }
    throw_error(ErrorType::Parse, "expected `" + tk + "` but got `" + cur().text + "`", cur().line, cur().col);
    return false;
}

Token &Parser::cur() const noexcept {
    return tokens[pos];
}
Token& Parser::peek() const noexcept {
    return tokens[pos + 1];
}

bool Parser::match(const TokenType t) const noexcept {
    return cur().type == t;
}

bool Parser::peek_match(const TokenType t) const noexcept {
    return peek().type == t;
}

bool Parser::follows_unit_spec() const noexcept {
    if (!match(TokenType::LT) || pos + 1 >= tokens.size()) return false;
    auto cursor = pos + 1;
    if (tokens[cursor].type == TokenType::NUM_LITERAL) {
        return tokens[cursor].text == "1" && cursor + 1 < tokens.size() &&
               tokens[cursor + 1].type == TokenType::GT;
    }
    while (cursor < tokens.size()) {
        if (tokens[cursor].type != TokenType::IDENTIFIER) return false;
        ++cursor;
        while (cursor < tokens.size() && tokens[cursor].type == TokenType::DOT) {
            ++cursor;
            if (cursor >= tokens.size() ||
                tokens[cursor].type != TokenType::IDENTIFIER) return false;
            ++cursor;
        }
        if (cursor < tokens.size() && tokens[cursor].type == TokenType::OPER_POW) {
            ++cursor;
            if (cursor < tokens.size() &&
                (tokens[cursor].type == TokenType::OPER_PLUS ||
                 tokens[cursor].type == TokenType::OPER_MINUS)) ++cursor;
            if (cursor >= tokens.size() ||
                tokens[cursor].type != TokenType::NUM_LITERAL ||
                tokens[cursor].text.find_first_of(".eE") != std::string::npos) return false;
            ++cursor;
        }
        if (cursor >= tokens.size()) return false;
        if (tokens[cursor].type == TokenType::GT) return true;
        if (tokens[cursor].type != TokenType::OPER_MUL &&
            tokens[cursor].type != TokenType::OPER_DIV) return false;
        ++cursor;
    }
    return false;
}
#define PARSER_BINOP(then, last, logic, ...) \
auto line = cur().line, col = cur().col;\
std::shared_ptr<ExprNode> node = last();   \
logic (__VA_ARGS__) {    \
auto op = token_to_binary_op(cur().type);\
advance();\
node = std::make_shared<BinaryNode>(line, col, node, op, then());         \
line = cur().line, col = cur().col;\
}\
return node;

#define PARSER_BINOP_L(last, logic,  ...) PARSER_BINOP(last, last, logic, __VA_ARGS__)

std::shared_ptr<ExprNode> Parser::parse_pipe() noexcept {
    auto line = cur().line, col = cur().col;
    auto node = parse_logical();
    while (match(TokenType::PIPE)) {
        advance();
        auto rhs = parse_logical();
        node = std::make_shared<PipeExprNode>(line, col, node, rhs);
        line = cur().line, col = cur().col;
    }
    return node;
}

std::shared_ptr<ExprNode> Parser::parse_arrow() noexcept {
    auto line = cur().line, col = cur().col;
    auto node = parse_pipe();
    if (match(TokenType::DOUBLE_ARROW)) {
        auto op = token_to_binary_op(cur().type);
        advance();
        node = std::make_shared<BinaryNode>(line, col, node, op, parse_pipe());
        while (match(TokenType::DOUBLE_ARROW)) {
            throw_error(ErrorType::Parse, "replacement rules cannot be chained", cur().line, cur().col);
            advance();
            (void)parse_pipe();
        }
    }
    return node;
}

std::shared_ptr<ExprNode> Parser::parse_logical() noexcept {
    PARSER_BINOP_L(parse_conjunction, while, match(TokenType::KW_OR))
}

std::shared_ptr<ExprNode> Parser::parse_conjunction() noexcept {
    PARSER_BINOP_L(parse_membership, while, match(TokenType::KW_AND))
}

std::shared_ptr<ExprNode> Parser::parse_membership() noexcept {
    auto line = cur().line, col = cur().col;
    auto node = parse_comparison();
    while (match(TokenType::KW_IN) || match(TokenType::KW_SUBSET) ||
           (match(TokenType::NOT) && peek_match(TokenType::KW_IN))) {
        BinaryNode::Op op;
        if (match(TokenType::NOT)) {
            advance();
            op = BinaryNode::Op::NotIn;
        } else {
            op = token_to_binary_op(cur().type);
        }
        advance();
        node = std::make_shared<BinaryNode>(line, col, node, op, parse_comparison());
        line = cur().line, col = cur().col;
    }
    return node;
}

std::shared_ptr<ExprNode> Parser::parse_comparison() noexcept {
    auto line = cur().line, col = cur().col;
    auto node = parse_as();
    bool compared = false;
    while (match(TokenType::EQ) || match(TokenType::EQUIVALENT) ||
           match(TokenType::NE) || match(TokenType::GT) ||
           match(TokenType::LT) || match(TokenType::LE) ||
           match(TokenType::GE)) {
        if (compared) {
            throw_error(ErrorType::Parse,
                        "comparison chains require parentheses",
                        cur().line, cur().col);
        }
        compared = true;
        const auto op = token_to_binary_op(cur().type);
        advance();
        node = std::make_shared<BinaryNode>(line, col, node, op, parse_as());
        line = cur().line, col = cur().col;
    }
    return node;
}

std::shared_ptr<ExprNode> Parser::parse_dot_addition() noexcept {
    PARSER_BINOP_L(parse_addition, while, match(TokenType::DOT_PLUS) || match(TokenType::DOT_MINUS))
}

std::shared_ptr<ExprNode> Parser::parse_addition() noexcept {
    PARSER_BINOP_L(parse_dot_multi, while,
        match(TokenType::OPER_PLUS) ||
        match(TokenType::OPER_MINUS) ||
        match(TokenType::BAR) ||
        match(TokenType::KW_XOR)
        )
}

std::shared_ptr<ExprNode> Parser::parse_dot_multi() noexcept {
    PARSER_BINOP_L(parse_multi, while, match(TokenType::DOT_MUL) || match(TokenType::DOT_DIV))
}

std::shared_ptr<ExprNode> Parser::parse_multi() noexcept {
    PARSER_BINOP_L(parse_term, while,
        cur().type == TokenType::OPER_MUL ||
        cur().type == TokenType::OPER_DIV ||
        cur().type == TokenType::OPER_LDIV ||
        cur().type == TokenType::OPER_MOD ||
        cur().type == TokenType::AMP
        )
}

std::shared_ptr<ExprNode> Parser::parse_exponent() noexcept {
    PARSER_BINOP(parse_term, parse_primary, if, match(TokenType::OPER_POW) || match(TokenType::DOT_POW))
}

std::shared_ptr<ExprNode> Parser::parse_term() noexcept {
    size_t line = cur().line, col = cur().col;

    switch (cur().type) {
    case TokenType::OPER_PLUS:
        advance();
        return std::make_shared<UnaryNode>(line, col, UnaryNode::Op::Pos, parse_term());
    case TokenType::OPER_MINUS:
    {
        advance();
        return std::make_shared<UnaryNode>(line, col, UnaryNode::Op::Neg, parse_term());
    }
    case TokenType::NOT:
    {
        advance();
        return std::make_shared<UnaryNode>(line, col, UnaryNode::Op::Not, parse_term());
    }
    default:return parse_exponent();
    }
}


std::shared_ptr<ExprStmtNode> Parser::parse_param_name() noexcept {
    size_t line = cur().line, col = cur().col;
    std::shared_ptr<ExprNode> id = std::make_shared<IdentifierNode>(line, col, cur().text);
    advance();
    return std::make_shared<ExprStmtNode>(line, col, id);
}


std::shared_ptr<ExprNode> Parser::parse_parenthesized_expression() noexcept {
    const size_t line = cur().line, col = cur().col;
    consume(TokenType::LPAREN, "(");
    auto first = parse_expr();
    if (!match(TokenType::COMMA)) {
        consume(TokenType::RPAREN, ")");
        return first;
    }

    std::vector<std::shared_ptr<ExprNode>> elements;
    elements.push_back(std::move(first));
    while (match(TokenType::COMMA)) {
        advance();
        if (match(TokenType::RPAREN)) {
            throw_error(ErrorType::Parse,
                        "TupleArityMismatch: tuple literals require at least two elements",
                        line, col);
            break;
        }
        elements.push_back(parse_expr());
    }
    consume(TokenType::RPAREN, ")");
    return std::make_shared<TupleLiteralNode>(line, col, std::move(elements));
}

std::shared_ptr<ExprNode> Parser::parse_set_literal() noexcept {
    const size_t line = cur().line, col = cur().col;
    consume(TokenType::LBRACE, "{");
    std::vector<std::shared_ptr<ExprNode>> elements;
    while (!match(TokenType::RBRACE) &&
           !match(TokenType::END_OF_FILE)) {
        elements.push_back(parse_expr());
        if (match(TokenType::RBRACE) ||
            match(TokenType::END_OF_FILE)) break;
        if (!consume(TokenType::COMMA, ",")) break;
    }
    consume(TokenType::RBRACE, "}");
    return std::make_shared<LiteralPayloadNode>(
        line, col, LiteralPayloadNode::Kind::Set, std::move(elements));
}

std::shared_ptr<ExprNode> Parser::parse_table_literal(size_t line, size_t col) noexcept {
    consume(TokenType::LBRACE, "{");
    std::vector<std::shared_ptr<ExprNode>> elements;
    while (!match(TokenType::RBRACE) && !match(TokenType::END_OF_FILE)) {
        elements.push_back(parse_pipe());
        if (!consume(TokenType::DOUBLE_ARROW, "=>")) break;
        elements.push_back(parse_expr());
        if (match(TokenType::RBRACE) || match(TokenType::END_OF_FILE)) break;
        if (!consume(TokenType::COMMA, ",")) break;
    }
    consume(TokenType::RBRACE, "}");
    return std::make_shared<LiteralPayloadNode>(
        line, col, LiteralPayloadNode::Kind::Table, std::move(elements));
}

std::shared_ptr<ExprNode> Parser::parse_primary() noexcept {
    size_t line = cur().line, col = cur().col;
    std::shared_ptr<ExprNode> primary;
    switch (cur().type) {
    case TokenType::NUM_LITERAL: {
        auto num = cur().text;
        const auto number_end_col = cur().col + num.size();
        const auto kind = num.find_first_of(".eE") == std::string::npos
            ? LiteralNode::Kind::Integer : LiteralNode::Kind::Float;
        advance();
        primary = std::make_shared<LiteralNode>(line, col, std::move(num), kind);
        if (match(TokenType::IDENTIFIER) && cur().text == "I" &&
            cur().line == line && cur().col == number_end_col) {
            const auto imaginary = std::make_shared<IdentifierNode>(cur().line, cur().col, "I");
            advance();
            primary = std::make_shared<BinaryNode>(line, col, primary,
                                                   BinaryNode::Op::Mul, imaginary);
        } else if (match(TokenType::LT) && cur().line == line &&
                   cur().col == number_end_col && follows_unit_spec()) {
            primary = std::make_shared<UnitAnnotatedExprNode>(
                line, col, primary, parse_unit_spec());
        }
        break;
    }
    case TokenType::NULL_LITERAL: {
        advance();
        primary = std::make_shared<LiteralNode>(line, col, "null", LiteralNode::Kind::Null);
        break;
    }
    case TokenType::STRING_LITERAL: {
        auto str = cur().text;
        advance();
        primary = std::make_shared<LiteralNode>(line, col, str, LiteralNode::Kind::String);
        break;
    }
    case TokenType::LPAREN: {
        primary = parse_parenthesized_expression();
        break;
    }
    case TokenType::IDENTIFIER: {
        auto id = cur().text;
        advance();
        primary = id == "table" && match(TokenType::LBRACE)
            ? parse_table_literal(line, col)
            : std::make_shared<IdentifierNode>(line, col, id);
        break;
    }
    case TokenType::TRUE_LITERAL:
    case TokenType::FALSE_LITERAL: {
        auto id = cur().text;
        advance();
        primary = std::make_shared<LiteralNode>(line, col, id, LiteralNode::Kind::Boolean);
        break;
    }
    case TokenType::KW_IF: {
        advance();
        primary = parse_if();
        break;
    }
    case TokenType::END_OF_FILE: {
        primary = nullptr;
        break;
    }
    case TokenType::LBRACK: {
        advance();
        std::vector<std::shared_ptr<ExprNode>> elements;
        if (!match(TokenType::RBRACK)) {
            while (true) {
                elements.push_back(parse_expr());
                if (match(TokenType::RBRACK)) break;
                consume(TokenType::COMMA, ",");
                if (match(TokenType::RBRACK)) break;
            }
        }
        consume(TokenType::RBRACK, "]");
        primary = std::make_shared<ArrayLiteralNode>(line, col, std::move(elements));
        break;
    }
    case TokenType::LBRACE: {
        size_t scan = pos + 1;
        size_t brace_depth = 1;
        size_t paren_depth = 0;
        size_t bracket_depth = 0;
        bool has_comma = false;
        bool has_statement = false;
        while (scan < tokens.size() && brace_depth > 0) {
            const auto token = tokens[scan].type;
            if (token == TokenType::LBRACE) brace_depth++;
            else if (token == TokenType::RBRACE) brace_depth--;
            else if (token == TokenType::LPAREN) paren_depth++;
            else if (token == TokenType::RPAREN && paren_depth > 0) paren_depth--;
            else if (token == TokenType::LBRACK) bracket_depth++;
            else if (token == TokenType::RBRACK && bracket_depth > 0) bracket_depth--;
            else if (brace_depth == 1 && paren_depth == 0 &&
                     bracket_depth == 0) {
                if (token == TokenType::COMMA) {
                    has_comma = true;
                    break;
                }
                switch (token) {
                case TokenType::KW_LET:
                case TokenType::KW_VAR:
                case TokenType::KW_RETURN:
                case TokenType::KW_IF:
                case TokenType::KW_LOOP:
                case TokenType::KW_WHILE:
                case TokenType::KW_BREAK:
                case TokenType::KW_CONTINUE:
                case TokenType::KW_SYM:
                case TokenType::KW_UNIT:
                case TokenType::KW_USE:
                case TokenType::KW_IMPORT:
                case TokenType::KW_FUNC:
                case TokenType::ASSIGN:
                    has_statement = true;
                    break;
                default:
                    break;
                }
            }
            scan++;
        }
        if (has_comma || !has_statement) {
            primary = parse_set_literal();
            break;
        }
        primary = parse_block();
        break;
    }
    default: {
        throw_error(ErrorType::Parse, "`" + cur().text + "` is wrong primary token", cur().line, cur().col);
        if (pos <= tokens.size()) advance();
        return nullptr;
    }
    }

    while (match(TokenType::LPAREN) || match(TokenType::LBRACK) || match(TokenType::DOT)) {
        switch (cur().type) {
        case TokenType::LPAREN: {
            size_t pline = cur().line, pcol = cur().col;
            advance();
            decltype(ExprsNode::exprs) params;
            std::vector<std::string> names;
            if (!match(TokenType::RPAREN)) {
                do {
                    std::string name;
                    if (match(TokenType::IDENTIFIER) && peek_match(TokenType::ASSIGN)) {
                        name = cur().text;
                        advance();
                        advance();
                    }
                    names.push_back(std::move(name));
                    params.push_back(parse_expr());

                    if (match(TokenType::RPAREN)) break;
                } while (consume(TokenType::COMMA, ","));
            }
            consume(TokenType::RPAREN, ")");
            auto call = std::make_shared<SuffixParenNode>(line, col, primary,
                std::make_shared<ExprsNode>(pline, pcol, std::move(params)));
            call->argument_names = std::move(names);
            primary = std::move(call);
            break;
        }
        case TokenType::LBRACK: {
            advance();
            auto e = parse_expr();
            consume(TokenType::RBRACK, "]");
            primary = std::make_shared<SuffixBracketNode>(line, col, primary, e);
            break;
        }
        case TokenType::DOT: {
            advance();
            auto ident = cur();
            if (match(TokenType::NUM_LITERAL)) {
                unsigned long position = 0;
                auto text = ident.text;
                std::erase(text, '_');
                const auto result = std::from_chars(text.data(), text.data() + text.size(), position);
                if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
                    position = 0;
                }
                advance();
                if (position == 0 || position > 256) {
                    throw_error(ErrorType::Parse,
                                "TupleIndexOutOfBounds: tuple positions start at 1",
                                ident.line, ident.col);
                    position = 1;
                }
                primary = std::make_shared<TupleGetExprNode>(
                    line, col, primary, static_cast<uint8_t>(position - 1));
            } else {
                if (match(TokenType::KW_SYM)) advance();
                else consume(TokenType::IDENTIFIER, "identifier");
                primary = std::make_shared<DotExprNode>(line, col, primary, std::make_shared<IdentifierNode>(ident.line, ident.col, ident.text));
            }
            break;
        }
        default: {
            throw_error(ErrorType::Parse, "`" + cur().text + "` is wrong primary token", cur().line, cur().col);
            break;
        }
        }
    }
    if (cur().line == line && is_primary_start(cur().type)) {
        if (primary && primary->kind == ASTKind::Literal &&
            match(TokenType::IDENTIFIER) && cur().text == "I") {
            throw_error(ErrorType::Parse,
                        "ComplexLiteralSpacing: `I` must immediately follow the numeric literal",
                        cur().line, cur().col);
        } else {
            throw_error(ErrorType::Parse,
                        "implicit multiplication is not supported; insert `*`",
                        cur().line, cur().col);
        }
    }
    if (cur().line == line && cur().type == TokenType::UNKNOWN && cur().text == "**") {
        throw_error(ErrorType::Parse,
                    "operator `**` is not supported; use `^`",
                    cur().line, cur().col);
        advance();
    }
    return primary;
}

std::shared_ptr<ExprNode> Parser::parse_as() noexcept {
    auto line = cur().line, col = cur().col;
    auto result = parse_dot_addition();
    while (match(TokenType::KW_AS)) {
        advance();
        if (match(TokenType::LT)) {
            result = std::make_shared<AsExprNode>(
                line, col, result, AsExprNode::Kind::Unit, parse_unit_spec());
        } else if (match(TokenType::IDENTIFIER) && cur().text == "num") {
            advance();
            if (match(TokenType::LT)) {
                throw_error(ErrorType::Parse,
                            "UnitStripLegacySyntax: use `as num` without a unit argument",
                            cur().line, cur().col);
                (void)parse_unit_spec();
            }
            result = std::make_shared<AsExprNode>(
                line, col, result, AsExprNode::Kind::Num);
        } else if (match(TokenType::IDENTIFIER) && cur().text == "scalar") {
            advance();
            result = std::make_shared<AsExprNode>(
                line, col, result, AsExprNode::Kind::Scalar);
        } else {
            auto cast_type = parse_type();
            result = std::make_shared<AsExprNode>(line, col, result, cast_type);
        }
    }
    return result;
}

std::shared_ptr<ExprNode> Parser::parse_expr() noexcept {
    return parse_arrow();
}

std::shared_ptr<StmtNode> Parser::parse_stmt() noexcept {
    re_parse:

    switch (cur().type) {
    case TokenType::KW_FUNC: {
        advance();
        return parse_func();
    }
    case TokenType::KW_UNIT: {
        advance();
        return parse_unit_decl();
    }
    case TokenType::KW_VAR: case TokenType::KW_LET: case TokenType::KW_CONST: {
        return parse_var();
    }
    case TokenType::KW_RETURN: {
        return parse_return();
    }
    case TokenType::KW_WHILE:
    case TokenType::KW_LOOP: {
        return parse_loop();
    }
    case TokenType::KW_STATIC: {
        advance();
        if (!cur_module->lib_name.empty()) {
            throw_error(ErrorType::Parse, "current module `" + cur_module->name + "` lib_name redefined", cur().line, cur().col);
        }
        const auto name = cur().text;
        consume(TokenType::STRING_LITERAL, "text");
        cur_module->lib_name = name;
        goto re_parse;
    }
    case TokenType::KW_BREAK: {
        size_t line = cur().line, col = cur().col;
        advance();
        return std::make_shared<BreakStmtNode>(line, col);
    }
    case TokenType::KW_CONTINUE: {
        size_t line = cur().line, col = cur().col;
        advance();
        return std::make_shared<ContinueStmtNode>(line, col);
    }
    case TokenType::KW_IMPORT: case TokenType::KW_USE: {
        return parse_import();
    }
    case TokenType::KW_SYM: {
        const auto line = cur().line, col = cur().col;
        advance();
        std::vector<std::string> ids;
        do {
            auto name = cur().text;
            consume(TokenType::IDENTIFIER, "identifier");
            ids.push_back(std::move(name));
            if (!match(TokenType::COMMA)) break;
            advance();
        } while (true);
        return std::make_shared<SymDeclNode>(line, col, std::move(ids));
    }
    default: {
        size_t line = cur().line, col = cur().col;
        auto expr = parse_expr();
        if (!expr) return nullptr;
        if (match(TokenType::ASSIGN)) {
            size_t depth = 0;
            for (auto* path = expr.get(); path->kind == ASTKind::SuffixBracket;
                 path = static_cast<SuffixBracketNode*>(path)->expr.get()) {
                if (++depth > UINT8_MAX) {
                    throw_error(ErrorType::Parse, "too many array path indices", line, col);
                    break;
                }
            }
            advance();
            auto rhs = parse_expr();
            return std::make_shared<AssignStmtNode>(line, col, expr, rhs);
        }
        return std::make_shared<ExprStmtNode>(line, col, expr);
    }
    }
}

std::shared_ptr<StmtNode> Parser::parse_import() noexcept {
    const bool selective = match(TokenType::KW_USE);
    advance();
    const auto line = cur().line, col = cur().col;
    auto name = cur().text;
    if (!consume(TokenType::IDENTIFIER, "module name")) return nullptr;
    while (match(TokenType::DOT) && peek_match(TokenType::IDENTIFIER)) {
        advance();
        name += '.' + cur().text;
        advance();
    }
    auto node = std::make_shared<ImportStmtNode>(line, col, std::move(name));
    if (!selective) {
        if (match(TokenType::KW_AS)) {
            advance();
            node->alias = cur().text;
            if (!consume(TokenType::IDENTIFIER, "module alias")) return nullptr;
        }
        return node;
    }
    if (!consume(TokenType::DOT, ".") || !consume(TokenType::LBRACE, "{")) return nullptr;
    do {
        auto member = cur().text;
        if (!consume(TokenType::IDENTIFIER, "imported name")) return nullptr;
        std::string alias;
        if (match(TokenType::KW_AS)) {
            advance();
            alias = cur().text;
            if (!consume(TokenType::IDENTIFIER, "import alias")) return nullptr;
        }
        node->members.emplace_back(std::move(member), std::move(alias));
        if (!match(TokenType::COMMA)) break;
        advance();
    } while (!match(TokenType::RBRACE));
    if (!consume(TokenType::RBRACE, "}")) return nullptr;
    return node;
}

std::shared_ptr<StmtNode> Parser::parse_loop() noexcept {
    const auto line = cur().line, col = cur().col;
    const bool conditional = match(TokenType::KW_WHILE);
    advance();
    std::shared_ptr<ExprNode> expr;
    if (conditional || !match(TokenType::LBRACE)) {
        if (match(TokenType::END_OF_FILE)) {
            throw_error(ErrorType::Parse, "expected loop expression", line, col);
            return nullptr;
        }
        expr = parse_expr();
        if (!expr || errd) return nullptr;
    }
    decltype(LoopStmtNode::body) body;
    if (!consume(TokenType::LBRACE, "{")) return nullptr;
    while (pos < tokens.size() && !match(TokenType::RBRACE)) {
        const size_t last_pos = pos;
        auto stmt = parse_stmt();
        if (stmt == nullptr) {
            break;
        }
        if (pos == last_pos) {
            break;
        }
        body.push_back(stmt);
    }
    consume(TokenType::RBRACE, "}");
    return std::make_shared<LoopStmtNode>(line, col, conditional, std::move(expr), std::move(body));
}

std::shared_ptr<StmtNode> Parser::parse_return() noexcept {
    const auto old_line = cur().line;
    advance();
    std::shared_ptr<ExprNode> expr = nullptr;
    auto line = cur().line, col = cur().col;
    if (old_line == line) {
        expr = parse_expr();
    }
    return std::make_shared<ReturnNode>(line, col,  expr);
}

std::shared_ptr<StmtNode> Parser::parse_var() noexcept {
    const bool is_let = match(TokenType::KW_LET);
    const bool is_mutable = match(TokenType::KW_VAR);
    const bool is_constant = match(TokenType::KW_CONST);
    advance();
    const auto line = cur().line, col = cur().col;
    if (is_let && match(TokenType::LPAREN)) {
        advance();
        decltype(TupleDeclNode::bindings) bindings;
        while (!match(TokenType::RPAREN)) {
            const auto& name = cur();
            if (!consume(TokenType::IDENTIFIER, "binding name")) return nullptr;
            bindings.push_back(std::make_shared<VarDeclNode>(
                name.line, name.col, name.text, type_pool.unknown(), false));
            if (!match(TokenType::COMMA)) break;
            advance();
        }
        if (!consume(TokenType::RPAREN, ")")) return nullptr;
        if (bindings.size() < 2) {
            throw_error(ErrorType::Parse,
                        "TupleArityMismatch: tuple bindings require at least two positions", line, col);
            return nullptr;
        }
        if (!consume(TokenType::ASSIGN, "=")) return nullptr;
        auto init = parse_expr();
        if (!init) {
            throw_error(ErrorType::Parse, "expected tuple initializer", line, col);
            return nullptr;
        }
        return std::make_shared<TupleDeclNode>(line, col, std::move(bindings), std::move(init));
    }
    auto id = cur().text;
    if (!consume(TokenType::IDENTIFIER, "identifier")) return nullptr;
    auto type = match(TokenType::ASSIGN) ? type_pool.unknown() : parse_type();
    if (!consume(TokenType::ASSIGN, "=")) return nullptr;
    auto declaration = std::make_shared<VarDeclNode>(line, col, std::move(id), std::move(type), is_mutable);
    declaration->is_constant = is_constant;
    declaration->init_value = parse_expr();
    return declaration;
}

std::shared_ptr<ExprNode> Parser::parse_if() noexcept {
    size_t line = cur().line, col = cur().col;
    auto cond = parse_expr();
    frame_count++;
    auto then = parse_block();
    std::shared_ptr<ExprNode> els = nullptr;
    if (match(TokenType::KW_ELSE)) {
        advance();
        if (match(TokenType::KW_IF)) {
            advance();
            els = parse_if();
        } else els = parse_block();
    }
    frame_count--;
    return std::make_shared<IfExprNode>(line, col, cond, then, els);
}

std::shared_ptr<ExprNode> Parser::parse_block() noexcept {
    size_t line = cur().line, col = cur().col;
    decltype(BlockExprNode::stmts) stmts;

    if (match(TokenType::LBRACE)) {
        advance();
    }

    while (pos < tokens.size() && !match(TokenType::RBRACE)) {
        const size_t last_pos = pos;
        auto stmt = parse_stmt();
        if (stmt == nullptr) {
            break;
        }
        if (pos == last_pos) {
            break;
        }
        stmts.push_back(stmt);
    }
    if (match(TokenType::RBRACE)) {
        advance();
    }
    if (!stmts.empty() && stmts.back()->kind == ASTKind::ExprStmt) {
        const auto expr_stmt = std::static_pointer_cast<ExprStmtNode>(stmts.back());
        stmts.back() = std::make_shared<TailReturnNode>(
            expr_stmt->line, expr_stmt->col, expr_stmt->expr);
    }
    return std::make_shared<BlockExprNode>(line, col, stmts);
}

std::shared_ptr<StmtNode> Parser::parse_func() noexcept {
    auto line = cur().line, col = cur().col;
    auto id = cur().text;
    if (match(TokenType::KW_SYM)) advance();
    else consume(TokenType::IDENTIFIER, "identifier");

    decltype(ParamsDeclNode::stmts) params;

    frame_count++;

    consume(TokenType::LPAREN, "(");
    auto psline = cur().line, pscol = cur().col;
    if (!match(TokenType::RPAREN)) {
        do {
            auto pid = cur().text;
            if (cur().type == TokenType::DOT_DOT_DOT) {
                advance();
                params.emplace_back("#", type_pool.basic(runtime::ValueKind::C_VaList));
            } else {
                advance();
                params.emplace_back(pid, parse_type());
            }
            if (match(TokenType::RPAREN)) { break; }
            if (!consume(TokenType::COMMA, ",")) break;
        } while (true);
    }
    consume(TokenType::RPAREN, ")");
    std::shared_ptr<Type> return_type;
    if (match(TokenType::ARROW)) {
        advance();
        return_type = parse_type();
    }
    else return_type = type_pool.unknown();
    if (match(TokenType::ASSIGN)) {
        if (Type::is_null_type(return_type.get())) {
            throw_error(ErrorType::Parse, "native function declare must be have return_type declare", line, col);
            return nullptr;
        }
        advance();
        auto sym = cur().text;
        consume(TokenType::STRING_LITERAL, "lib symbol");
        cur_module->native_funcs.push_back(std::make_shared<NativeFuncDeclNode>(
        line, col, id,
        std::make_shared<ParamsDeclNode>(psline, pscol, params),
        return_type, sym
        ));
        return parse_stmt();
    }
    auto body = std::static_pointer_cast<BlockExprNode>(parse_block());
    frame_count--;
    return std::make_shared<FuncImplNode>(
        line, col, id,
        std::make_shared<ParamsDeclNode>(psline, pscol, params),
        return_type, body
        );
}

std::shared_ptr<Type> Parser::parse_type() noexcept {
    auto type = parse_type_primary();
    if (type && match(TokenType::QUESTION)) {
        advance();
        return type_pool.nullable(std::move(type));
    }
    return type;
}

std::shared_ptr<Type> Parser::parse_type_primary() noexcept {
    switch (cur().type) {
    case TokenType::NULL_LITERAL:
        advance();
        return type_pool.basic(runtime::ValueKind::Null);
    case TokenType::KW_FUNC: {
        advance();
        if (!match(TokenType::LPAREN))
            return type_pool.function({}, type_pool.unknown(), true);
        consume(TokenType::LPAREN, "(");
        std::vector<std::shared_ptr<Type>> params;
        if (!match(TokenType::RPAREN)) {
            do {
                params.push_back(parse_type());
                if (!match(TokenType::COMMA)) break;
                advance();
            } while (!match(TokenType::RPAREN));
        }
        consume(TokenType::RPAREN, ")");
        consume(TokenType::ARROW, "->");
        return type_pool.function(std::move(params), parse_type());
    }
    case TokenType::IDENTIFIER: {
        auto id = cur().text;
        advance();
        while (match(TokenType::DOT)) {
            advance();
            id += "." + cur().text;
            consume(TokenType::IDENTIFIER, "type name");
        }
        static const std::unordered_map<std::string, runtime::ValueKind> basic_types = {
            {"bool", runtime::ValueKind::Bool}, {"null", runtime::ValueKind::Null},
            {"rule", runtime::ValueKind::Rule},
            {"basis", runtime::ValueKind::Basis},
            {"rng", runtime::ValueKind::Random},
            {"sparse", runtime::ValueKind::Sparse},
            {"assumptions", runtime::ValueKind::Assumptions},
            {"cptr", runtime::ValueKind::C_Ptr}
        };
        static const std::unordered_map<std::string, runtime::NumericConstraint> numeric_types = {
            {"num", runtime::NumericConstraint::Any},
            {"int", runtime::NumericConstraint::Integer},
            {"frac", runtime::NumericConstraint::Rational},
            {"real", runtime::NumericConstraint::Real},
            {"complex", runtime::NumericConstraint::Complex}
        };
        std::shared_ptr<Type> type;
        if (const auto it = numeric_types.find(id); it != numeric_types.end()) {
            if (match(TokenType::LT)) return type_pool.numeric(parse_unit_spec(), it->second);
            return type_pool.numeric(it->second);
        }
        if (const auto it = basic_types.find(id); it != basic_types.end()) {
            type = type_pool.basic(it->second);
        } else if (id == "text") {
            type = type_pool.string();
        } else if (id == "Equivalence") {
            type = type_pool.equivalence();
        } else if (id == "condition") {
            type = type_pool.named(bridge::adt_type::Condition);
        }
        if (type) return type;
        if (id == "table" && !match(TokenType::LT)) return type_pool.basic(runtime::ValueKind::Table);
        std::vector<std::shared_ptr<Type>> args;
        if (match(TokenType::LT)) {
            advance();
            do {
                args.push_back(parse_type());
                if (match(TokenType::GT)) break;
                consume(TokenType::COMMA, ",");
            } while (true);
            consume(TokenType::GT, ">");
        }
        if (id == "array") {
            if (args.size() != 1) {
                throw_error(ErrorType::Parse, "array type requires exactly one element type", cur().line, cur().col);
                return type_pool.array(type_pool.unknown());
            }
            return type_pool.array(args.front());
        }
        if (id == "table" && args.size() != 2) {
            throw_error(ErrorType::Parse, "table type requires key and value types", cur().line, cur().col);
            return type_pool.unknown();
        }
        return type_pool.named(id, std::move(args));
    }
    case TokenType::LPAREN: {
        const auto line = cur().line;
        const auto col = cur().col;
        advance();
        std::vector<std::shared_ptr<Type>> elements;
        elements.push_back(parse_type());
        if (!match(TokenType::COMMA)) {
            consume(TokenType::RPAREN, ")");
            throw_error(ErrorType::Parse,
                        "TupleArityMismatch: tuple types require at least two elements",
                        line, col);
            return type_pool.unknown();
        }
        while (match(TokenType::COMMA)) {
            advance();
            if (match(TokenType::RPAREN)) break;
            elements.push_back(parse_type());
        }
        consume(TokenType::RPAREN, ")");
        if (elements.size() < 2) {
            throw_error(ErrorType::Parse,
                        "TupleArityMismatch: tuple types require at least two elements",
                        line, col);
            return type_pool.unknown();
        }
        return type_pool.tuple(std::move(elements));
    }
    default: {
        throw_error(ErrorType::Parse, "wrong type decl: `" + cur().text + "`", cur().line, cur().col);
        return nullptr;
    }
    }
}

UnitSpec Parser::parse_unit_spec() noexcept {
    UnitSpec result;
    consume(TokenType::LT, "<");
    if (match(TokenType::NUM_LITERAL) && cur().text == "1") {
        ++pos;
        consume(TokenType::GT, ">");
        return result;
    }
    int operation_sign = 1;
    while (pos < tokens.size() && !match(TokenType::GT) &&
           !match(TokenType::END_OF_FILE)) {
        const auto factor_line = cur().line;
        const auto factor_col = cur().col;
        std::string name = cur().text;
        consume(TokenType::IDENTIFIER, "unit name");
        while (match(TokenType::DOT)) {
            ++pos;
            name += "." + cur().text;
            consume(TokenType::IDENTIFIER, "unit name");
        }
        int exponent = 1;
        if (match(TokenType::OPER_POW)) {
            ++pos;
            int sign = 1;
            if (match(TokenType::OPER_MINUS) || match(TokenType::OPER_PLUS)) {
                if (match(TokenType::OPER_MINUS)) sign = -1;
                ++pos;
            }
            if (!match(TokenType::NUM_LITERAL) || cur().text.find_first_of(".eE") != std::string::npos) {
                throw_error(ErrorType::Parse, "unit exponent must be an integer", factor_line, factor_col);
                exponent = 0;
            } else {
                auto text = cur().text;
                std::erase(text, '_');
                const auto parsed = std::from_chars(text.data(), text.data() + text.size(), exponent);
                if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
                    throw_error(ErrorType::Parse, "unit exponent is out of range", factor_line, factor_col);
                    exponent = 0;
                } else {
                    exponent *= sign;
                }
                ++pos;
            }
        }
        result.factors.push_back({std::move(name), exponent * operation_sign});
        if (match(TokenType::GT)) break;
        if (match(TokenType::OPER_MUL)) operation_sign = 1;
        else if (match(TokenType::OPER_DIV)) operation_sign = -1;
        else {
            throw_error(ErrorType::Parse, "expected `*`, `/`, or `>` in unit expression",
                        cur().line, cur().col);
            break;
        }
        ++pos;
    }
    consume(TokenType::GT, ">");
    return result;
}

std::shared_ptr<StmtNode> Parser::parse_unit_decl() noexcept {
    const auto line = cur().line;
    const auto col = cur().col;
    const auto name = cur().text;
    consume(TokenType::IDENTIFIER, "unit name");
    std::shared_ptr<ExprNode> definition;
    if (match(TokenType::ASSIGN)) {
        advance();
        definition = parse_expr();
    }
    return std::make_shared<UnitDeclNode>(line, col, name, std::move(definition));
}

std::shared_ptr<Module> Parser::parse_module(const std::string &name) noexcept {
    const auto save_cur_mod = cur_module;
    cur_module = std::make_shared<Module>(name, decltype(Module::decls){});
    while (pos < tokens.size() && tokens[pos].type != TokenType::END_OF_FILE) {
        auto stmt = parse_stmt();
        if (errd) break;
        if (stmt) cur_module->decls.push_back(std::move(stmt));
    }
    auto result = cur_module;
    cur_module = save_cur_mod;
    return result;
}


}
#undef PARSER_BINOP_R
#undef PARSER_BINOP_L
#undef advance
