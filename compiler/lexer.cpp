#include "lexer.hpp"

#include <algorithm>
#include <format>
#include <unordered_map>
#include <iostream>
#include <sstream>

namespace lmx {

std::ostream& operator<<(std::ostream& os, const Token& t) {
    os << "Token(" << to_string(t.type)
       << ", " << t.text << ", " << t.line << ", " << t.col << ')';
    return os;
}

void Lexer::advance() {
    pos++;
    col++;
}
void Lexer::advance_and_newline() {
    if (content[pos] == '\n') {
        pos++;
        line++;
        col = 1;
    } else {
        advance();
    }
}

bool Lexer::valid_pos() const {
    return pos < content.size();
}

Token Lexer::next(const bool after_dot) {
    while (valid_pos() && isspace(content[pos])) {
        advance_and_newline();
    }
    if (pos >= content.size()) {
        return {TokenType::END_OF_FILE,"", line, col};
    }

    switch (content[pos]) {
        case '+': {
            advance();
            return {TokenType::OPER_PLUS, "+", line, col - 1};
        }
        case '-': {
            advance();
            if (content[pos] == '>') {
                advance();
                return {TokenType::ARROW, "->", line, col - 2};
            }
            return {TokenType::OPER_MINUS, "-", line, col - 1};
        }
        case '*': {
            advance();
            if (content[pos] == '*') {
                advance();
                return {TokenType::UNKNOWN, "**", line, col - 2};
            }
            return {TokenType::OPER_MUL, "*", line, col - 1};
        }
        case '/': {
            advance();
            return {TokenType::OPER_DIV, "/", line, col - 1};
        }
        case '\\': {
            advance();
            return {TokenType::OPER_LDIV, "\\", line, col - 1};
        }
        case '%': {
            advance();
            return {TokenType::OPER_MOD, "%", line, col - 1};
        }
        case '=': {
            advance();
            if (content[pos] == '=') {
                advance();
                if (content[pos] == '=') {
                    advance();
                    return {TokenType::EQUIVALENT, "===", line, col - 3};
                }
                return {TokenType::EQ, "==", line, col - 2};
            }
            if (content[pos] == '>') {
                advance();
                return {TokenType::DOUBLE_ARROW, "=>", line, col - 2};
            }
            return {TokenType::ASSIGN, "=", line, col - 1};
        }
        case '>': {
            advance();
            if (content[pos] == '=') {
                advance();
                return {TokenType::GE, ">=", line, col - 1};
            }
            return {TokenType::GT, ">", line, col - 1};
        }
        case '<': {
            advance();
            if (content[pos] == '=') {
                advance();
                return {TokenType::LE, "<=", line, col - 1};
            }
            return {TokenType::LT, "<", line, col - 1};
        }
        case ':': {
            advance();
            if (content[pos] == ':') {
                advance();
                return {TokenType::COL_COLON, "::", line, col - 1};
            }
            return {TokenType::COLON, ":", line, col - 1};
        }
        case '^': {
            advance();
            return {TokenType::OPER_POW, "^", line, col - 1};
        }
        case '#': {
            while (pos < content.size() && content[pos] != '\n')
                advance();
            if (pos < content.size()) advance_and_newline();
            return next(after_dot);
        }
        case '"': {
            advance();
            std::string str;
            if (!valid_pos()) return {TokenType::UNKNOWN, "", line, col - 1};

            while (valid_pos() && content[pos] != '"') {
                if (content[pos] == '\\') {
                    advance();
                    if (!valid_pos()) return {TokenType::UNKNOWN, "", line, col - 1};
                    switch (content[pos]) {
                        case 'n': str += '\n'; break;
                        case 't': str += '\t'; break;
                        case 'r': str += '\r'; break;
                        case 'b': str += '\b'; break;
                        case 'f': str += '\f'; break;
                        case 'v': str += '\v'; break;
                        case '0': str += '\0'; break;
                        default: str += content[pos]; break;
                    }
                    advance();
                    continue;
                }
                str += content[pos];
                advance();
            }
            if (!valid_pos() || content[pos] != '"')
                return {TokenType::UNKNOWN, str, line, col - str.size() - 1};

            advance();
            return {TokenType::STRING_LITERAL, str, line, col - str.size() - 1};
        }
        case '(': {
            advance();
            return {TokenType::LPAREN, "(", line, col - 1};
        }
        case ')': {
            advance();
            return {TokenType::RPAREN, ")", line, col - 1};
        }
        case '{': {
            advance();
            return {TokenType::LBRACE, "{", line, col - 1};
        }
        case '}': {
            advance();
            return {TokenType::RBRACE, "}", line, col - 1};
        }
        case '[': {
            advance();
            return {TokenType::LBRACK, "[", line, col - 1};
        }
        case ']': {
            advance();
            return {TokenType::RBRACK, "]", line, col - 1};
        }
        case ',': {
            advance();
            return {TokenType::COMMA, ", ", line, col - 1};
        }
        case '!': {
            advance();
            if (content[pos] == '=') {
                advance();
                return {TokenType::NE, "!=", line, col - 1};
            }
            return {TokenType::NOT, "!", line, col - 1};
        }
        case '?': {
            advance();
            return {TokenType::QUESTION, "?", line, col - 1};
        }
        case '|': {
            advance();
            if (content[pos] == '>') {
                advance();
                return {TokenType::PIPE, "|>", line, col - 1};
            }
            return {TokenType::BAR, "|", line, col - 1};
        }
        case '&': {
            advance();
            return {TokenType::AMP, "&", line, col - 1};
        }
        case '.': {
            advance();
            if (content[pos] == '.' && content[pos + 1] == '.') {
                advance();
                advance();
                return {TokenType::DOT_DOT_DOT, "...", line, col - 3};
            }
            switch (content[pos]) {
            case '+': advance(); return {TokenType::DOT_PLUS, ".+", line, col - 2};
            case '-': advance(); return {TokenType::DOT_MINUS, ".-", line, col - 2};
            case '*': advance(); return {TokenType::DOT_MUL, ".*", line, col - 2};
            case '/': advance(); return {TokenType::DOT_DIV, "./", line, col - 2};
            case '^': advance(); return {TokenType::DOT_POW, ".^", line, col - 2};
            default: return {TokenType::DOT, ".", line, col - 1};
            }
        }
        default: {
            if (isdigit(content[pos])) {
                const auto cur_line = line, cur_col = col, start = pos;
                while (valid_pos() && (isdigit(content[pos]) || content[pos] == '_')) {
                    advance();
                }
                if (!after_dot && pos + 1 < content.size() &&
                    content[pos] == '.' && isdigit(content[pos + 1])) {
                    advance();
                    while (valid_pos() && (isdigit(content[pos]) || content[pos] == '_')) {
                        advance();
                    }
                }
                if (valid_pos() && (content[pos] == 'e' || content[pos] == 'E')) {
                    auto exponent = pos + 1;
                    if (exponent < content.size() &&
                        (content[exponent] == '+' || content[exponent] == '-')) ++exponent;
                    if (exponent < content.size() && isdigit(content[exponent])) {
                        while (pos <= exponent) advance();
                        while (valid_pos() && (isdigit(content[pos]) || content[pos] == '_')) {
                            advance();
                        }
                    }
                }
                return {TokenType::NUM_LITERAL, content.substr(start, pos - start), cur_line, cur_col};
            }
            if (isalpha(content[pos]) || content[pos] == '_') {
                std::string id;
                const auto cur_line = line;
                const auto cur_col = col;
                while (isalnum(content[pos])|| content[pos] == '_') {
                    id += content[pos];
                    advance();
                }
                static const std::unordered_map<std::string, TokenType> keywords = {
                    {"func", TokenType::KW_FUNC},
                    {"return", TokenType::KW_RETURN},
                    {"if", TokenType::KW_IF},
                    {"else", TokenType::KW_ELSE},
                    {"let", TokenType::KW_LET},
                    {"var", TokenType::KW_VAR},
                    {"const", TokenType::KW_CONST},
                    {"unit", TokenType::KW_UNIT},
                    {"module", TokenType::KW_MODULE},
                    {"use", TokenType::KW_USE},
                    {"and", TokenType::KW_AND},
                    {"or", TokenType::KW_OR},
                    {"loop", TokenType::KW_LOOP},
                    {"break", TokenType::KW_BREAK},
                    {"continue", TokenType::KW_CONTINUE},
                    {"as", TokenType::KW_AS},
                    {"while", TokenType::KW_WHILE},
                    {"for", TokenType::KW_FOR},
                    {"in", TokenType::KW_IN},
                    {"subset", TokenType::KW_SUBSET},
                    {"xor", TokenType::KW_XOR},
                    {"not", TokenType::NOT},    // 让! 和 not等价
                    {"import", TokenType::KW_IMPORT},
                    {"sym", TokenType::KW_SYM},
                    {"true", TokenType::TRUE_LITERAL},
                    {"false", TokenType::FALSE_LITERAL},
                    {"null", TokenType::NULL_LITERAL},
                    {"static", TokenType::KW_STATIC},
                };
                if (const auto it = keywords.find(id); it != keywords.end()) {
                    return {it->second, id, cur_line, cur_col};
                }
                return {TokenType::IDENTIFIER, id, cur_line, cur_col};
            }
        }
    }

    auto token = Token{TokenType::UNKNOWN, std::string(1, content[pos]), line, col};
    advance();
    return token;
}

std::vector<Token> Lexer::tokenize(const std::string& code) {
    content = code;
    has_err = false;
    pos = 0;
    col = 1;
    line = 1;
    std::vector<Token> tokens;
    while (pos < content.size()) {
        tokens.push_back(next(!tokens.empty() && tokens.back().type == TokenType::DOT));
    }
    if (tokens.empty() || tokens.back().type != TokenType::END_OF_FILE) tokens.push_back({TokenType::END_OF_FILE, "", line, col});
    return tokens;
}

std::string Lexer::error(const std::vector<Token>& tokens, const size_t origin_lineno) {
    std::string k;

    std::unordered_map<size_t, std::vector<size_t>> line_errors;
    for (const auto& token : tokens) {
        if (token.type == TokenType::UNKNOWN) {
            line_errors[token.line].push_back(token.col);
        }
    }

    for (const auto& [lineno, cols] : line_errors) {
        std::string line_content = [&]{
            std::istringstream iss(content);
            std::string line_con;
            for (size_t i = 0; i < lineno - origin_lineno - 1; i++) {
                if (!std::getline(iss, line_con)) return std::string("");
            }
            std::getline(iss, line_con);
            return line_con;
        }();

        std::string caret_line;
        if (!cols.empty()) {
            caret_line.assign(cols.back() + 1, ' ');
            for (const size_t col : cols) caret_line[col - 1] = '^';
        }

        k += std::format(
            "In line {}, file {}:\n>>> {}\n    {}\n",
            lineno,
            filename,
            line_content,
            caret_line
        );
    }

    return k;
}

}
