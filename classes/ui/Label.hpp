#ifndef LABEL_HPP
#define LABEL_HPP

#include "UI.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

// Read-only text. Wraps to its width; '\n' starts a new line.
// Fixed text sizes itself to fit; live text (a getter) reserves `lines` rows.
// Like the other widgets that measure text, build it after the window opens.
class Label : public UI {
  public:
	using Getter = std::function<std::string()>;

  private:
	Getter		  _getText;
	raylib::Color _color;
	int			  _size;
	// Wrapping measures every word, so it is redone only when text changes.
	mutable std::string				 _wrappedText;
	mutable std::vector<std::string> _lines;

	static constexpr float _lineGap = 4.0f;

	std::vector<std::string> wrap(const std::string &text) const;
	float					 lineHeight() const noexcept;

  public:
	Label(const std::string &text, float width = 240.0f,
		  raylib::Color color = _textColor, int fontSize = _fontSize);
	Label(const Getter &getText, float width, std::size_t lines = 1,
		  raylib::Color color = _textColor, int fontSize = _fontSize);
	Label(Label &&other) noexcept = default;
	Label(const Label &other) = default;
	Label &operator=(Label &&other) noexcept = default;
	Label &operator=(const Label &other) = default;
	~Label() noexcept override = default;

	bool update(raylib::Vector2 mouse, Focus &focus) override;
	void draw() const override;

	std::string_view className() const noexcept override;
};

#endif // LABEL_HPP
