#include "Label.hpp"

#include <sstream>

Label::Label(const std::string &text, float width, raylib::Color color,
			 int fontSize)
	: UI(raylib::Rectangle(0, 0, width, 0)), _getText([text] { return text; }),
	  _color(color), _size(fontSize) {
	const std::size_t lines = wrap(text).size();
	setSize(raylib::Vector2(width, lines * lineHeight() - _lineGap));
}

Label::Label(const Getter &getText, float width, std::size_t lines,
			 raylib::Color color, int fontSize)
	: UI(raylib::Rectangle(0, 0, width, 0)), _getText(getText), _color(color),
	  _size(fontSize) {
	setSize(raylib::Vector2(width, lines * lineHeight() - _lineGap));
}

float Label::lineHeight() const noexcept {
	return static_cast<float>(_size) + _lineGap;
}

// Greedy word wrap to the label's width, keeping explicit line breaks.
std::vector<std::string> Label::wrap(const std::string &text) const {
	std::vector<std::string> lines;
	std::istringstream		 paragraphs(text);
	std::string				 paragraph;
	while (std::getline(paragraphs, paragraph)) {
		std::istringstream words(paragraph);
		std::string		   word;
		std::string		   line;
		while (words >> word) {
			const std::string candidate =
				line.empty() ? word : line + " " + word;
			if (!line.empty() &&
				MeasureText(candidate.c_str(), _size) > _bounds.width) {
				lines.push_back(line);
				line = word;
			} else {
				line = candidate;
			}
		}
		lines.push_back(line);
	}
	if (lines.empty()) lines.push_back("");
	return lines;
}

bool Label::update(raylib::Vector2 mouse, Focus &focus) {
	(void)focus;
	return _visible && contains(mouse);
}

void Label::draw() const {
	if (!_visible || !_getText) return;
	const std::string text = _getText();
	if (text != _wrappedText || _lines.empty()) {
		_lines = wrap(text);
		_wrappedText = text;
	}
	float y = _bounds.y;
	for (const std::string &line : _lines) {
		if (y + _size > _bounds.y + _bounds.height + _lineGap) break;
		DrawText(line.c_str(), static_cast<int>(_bounds.x), static_cast<int>(y),
				 _size, _color);
		y += lineHeight();
	}
}

std::string_view Label::className() const noexcept {
	return "Label";
}
