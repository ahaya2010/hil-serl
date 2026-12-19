#pragma once

#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

inline std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char character : value) {
        if (character == '"' || character == '\\') {
            out << '\\' << character;
        } else if (character < 0x20) {
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                << static_cast<unsigned int>(character) << std::dec;
        } else {
            out << character;
        }
    }
    out << '"';
    return out.str();
}

template <typename Values>
void json_array(std::ostream& out, const Values& values) {
    out << '[';
    bool first = true;
    for (const auto& value : values) {
        if (!std::isfinite(static_cast<double>(value))) {
            throw std::runtime_error("Cannot serialize nonfinite measurements");
        }
        if (!first) {
            out << ',';
        }
        out << value;
        first = false;
    }
    out << ']';
}
