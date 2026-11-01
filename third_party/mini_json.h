// Minimal JSON reader, just enough for glTF files (the bundled json.hpp is the
// multi-header nlohmann layout and cannot be included on its own).
#pragma once
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

struct MiniJson {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    double number = 0.0;
    bool boolean = false;
    std::string string;
    std::vector<MiniJson> array;
    std::map<std::string, MiniJson> object;

    bool contains(const std::string& key) const { return type == Object && object.count(key) > 0; }
    size_t size() const { return type == Array ? array.size() : object.size(); }

    const MiniJson& operator[](const std::string& key) const {
        auto it = object.find(key);
        if (type != Object || it == object.end()) fail("missing key '" + key + "'");
        return it->second;
    }
    const MiniJson& operator[](const char* key) const { return (*this)[std::string(key)]; }
    const MiniJson& operator[](int index) const {
        if (type != Array || index < 0 || static_cast<size_t>(index) >= array.size()) fail("bad array index");
        return array[index];
    }

    std::vector<MiniJson>::const_iterator begin() const { return array.begin(); }
    std::vector<MiniJson>::const_iterator end() const { return array.end(); }

    template <typename T> T get() const;
    template <typename T> T value(const std::string& key, T fallback) const {
        return contains(key) ? object.at(key).get<T>() : fallback;
    }

    static MiniJson parse(std::istream& in) {
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        MiniJson v = parseValue(text, pos);
        return v;
    }

private:
    [[noreturn]] static void fail(const std::string& msg) {
        std::cerr << "JSON error: " << msg << "\n";
        std::exit(EXIT_FAILURE);
    }
    static void skipWs(const std::string& s, size_t& p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }
    static std::string parseString(const std::string& s, size_t& p) {
        std::string out;
        ++p;  // opening quote
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') {
                ++p;
                switch (s[p]) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        unsigned code = static_cast<unsigned>(std::strtoul(s.substr(p + 1, 4).c_str(), nullptr, 16));
                        p += 4;
                        if (code < 0x80) out += static_cast<char>(code);
                        else if (code < 0x800) {
                            out += static_cast<char>(0xC0 | (code >> 6));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        } else {
                            out += static_cast<char>(0xE0 | (code >> 12));
                            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (code & 0x3F));
                        }
                        break;
                    }
                    default: out += s[p]; break;  // \" \\ \/
                }
            } else {
                out += s[p];
            }
            ++p;
        }
        ++p;  // closing quote
        return out;
    }
    static MiniJson parseValue(const std::string& s, size_t& p) {
        skipWs(s, p);
        if (p >= s.size()) fail("unexpected end of input");
        MiniJson v;
        const char c = s[p];
        if (c == '{') {
            v.type = Object;
            ++p;
            skipWs(s, p);
            if (s[p] == '}') { ++p; return v; }
            for (;;) {
                skipWs(s, p);
                std::string key = parseString(s, p);
                skipWs(s, p);
                if (s[p++] != ':') fail("expected ':'");
                v.object[key] = parseValue(s, p);
                skipWs(s, p);
                if (s[p] == ',') { ++p; continue; }
                if (s[p] == '}') { ++p; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            v.type = Array;
            ++p;
            skipWs(s, p);
            if (s[p] == ']') { ++p; return v; }
            for (;;) {
                v.array.push_back(parseValue(s, p));
                skipWs(s, p);
                if (s[p] == ',') { ++p; continue; }
                if (s[p] == ']') { ++p; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.type = String;
            v.string = parseString(s, p);
        } else if (s.compare(p, 4, "true") == 0) {
            v.type = Bool; v.boolean = true; p += 4;
        } else if (s.compare(p, 5, "false") == 0) {
            v.type = Bool; v.boolean = false; p += 5;
        } else if (s.compare(p, 4, "null") == 0) {
            p += 4;
        } else {
            char* end = nullptr;
            v.type = Number;
            v.number = std::strtod(s.c_str() + p, &end);
            if (end == s.c_str() + p) fail("unexpected character");
            p = static_cast<size_t>(end - s.c_str());
        }
        return v;
    }
};

template <> inline int MiniJson::get<int>() const { return static_cast<int>(number); }
template <> inline size_t MiniJson::get<size_t>() const { return static_cast<size_t>(number); }
template <> inline float MiniJson::get<float>() const { return static_cast<float>(number); }
template <> inline double MiniJson::get<double>() const { return number; }
template <> inline bool MiniJson::get<bool>() const { return boolean; }
template <> inline std::string MiniJson::get<std::string>() const { return string; }
