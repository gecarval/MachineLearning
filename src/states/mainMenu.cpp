#include "Checkbox.hpp"
#include "Dropdown.hpp"
#include "FlexBox.hpp"
#include "Label.hpp"
#include "Machine.hpp"

#include <vector>

constexpr raylib::Vector2 BUTTON_SIZE(200.0f, 50.0f);
constexpr raylib::Vector2 MODE_BUTTON_SIZE(300.0f, 44.0f);
constexpr float			  BUTTON_SPACING = 10.0f;
constexpr float			  MENU_PADDING = 0.0f;
constexpr float			  TITLE_BOTTOM = 130.0f; // menus start below this

// Available resolutions
static const std::vector<Resolution> RESOLUTIONS = {{1920, 1080}, {1600, 900},
													{1440, 900},  {1366, 768},
													{1280, 720},  {800, 600}};

static std::vector<std::string> resolutionNames() {
	std::vector<std::string> names;
	for (const Resolution &resolution : RESOLUTIONS)
		names.push_back(resolution.toString());
	return (names);
}

// Index of the resolution the window has now, or 1280x720 if none matches.
static std::size_t currentResolution() {
	for (std::size_t i = 0; i < RESOLUTIONS.size(); i++)
		if (RESOLUTIONS[i].width == GetScreenWidth() &&
			RESOLUTIONS[i].height == GetScreenHeight())
			return (i);
	return (4);
}

// Keeps an untitled (so not draggable) box centred, but never over the title.
static void centre(FlexBox &box) {
	const raylib::Vector2 size = box.getSize();
	const float y = std::max(TITLE_BOTTOM, (GetScreenHeight() - size.y) / 2.0f);
	box.setPosition(raylib::Vector2((GetScreenWidth() - size.x) / 2.0f, y));
}

static void drawCentred(const char *text, int y, int fontSize, Color color) {
	const int width = MeasureText(text, fontSize);
	DrawText(text, (GetScreenWidth() - width) / 2, y, fontSize, color);
}

static void drawTitle(const char *title, const char *subtitle = nullptr) {
	const int fontSize = std::min(64, GetScreenWidth() / 20);
	drawCentred(title, 20, fontSize, DARKGREEN);
	if (subtitle) drawCentred(subtitle, 30 + fontSize, 20, DARKGRAY);
}

// Titled so it has a dark background: labels are light text.
static FlexBox &settingsMenu(Machine &mch) {
	static FlexBox	   menu("Display", raylib::Vector2());
	static std::size_t resolutionIndex = currentResolution();
	static bool		   built = false;
	if (!built) {
		menu.add<Dropdown>(
			"Resolution", resolutionNames(), [] { return resolutionIndex; },
			[](std::size_t index) {
				resolutionIndex = index;
				SetWindowSize(RESOLUTIONS[index].width,
							  RESOLUTIONS[index].height);
			},
			raylib::Vector2(BUTTON_SIZE.x, 44.0f));
		menu.add<Checkbox>(
			"Fullscreen", [] { return IsWindowFullscreen(); },
			[](bool value) {
				if (value != IsWindowFullscreen()) ToggleFullscreen();
			},
			raylib::Vector2(BUTTON_SIZE.x, 28.0f));
		menu.add<Button>(
			"Back", [&mch]() { mch.state = STATE::MENU::MAIN; }, BUTTON_SIZE);
		built = true;
	}
	return (menu);
}

int handleSettingState(Machine &machine) {
	if (IsKeyPressed(KEY_ESCAPE)) return (STATE::MENU::MAIN);
	static PanelAnchor anchor;
	FlexBox			  &menu = settingsMenu(machine);
	anchor.apply(menu, [](raylib::Vector2 size) {
		return raylib::Vector2((GetScreenWidth() - size.x) / 2.0f,
							   (GetScreenHeight() - size.y) / 2.0f);
	});
	menu.update(GetMousePosition(), machine.focus);

	BeginDrawing();
	ClearBackground(RAYWHITE);
	drawTitle("SETTINGS");
	menu.draw();
	menu.drawOverlay();
	DrawFPS(drawFpsPos.x, drawFpsPos.y);
	EndDrawing();
	return (machine.state);
}

// One button per model, each with a line saying what it shows.
static void addMode(FlexBox &menu, const char *name, const char *about,
					const std::function<void()> &open) {
	menu.add<Button>(name, open, MODE_BUTTON_SIZE);
	menu.add<Label>(about, MODE_BUTTON_SIZE.x, DARKGRAY);
}

static FlexBox &mainMenu(Machine &mch) {
	static FlexBox menu("", raylib::Vector2(), FlexBox::Direction::Column,
						MENU_PADDING, BUTTON_SPACING);
	static bool	   built = false;
	if (!built) {
		addMode(menu, "1. Perceptron",
				"One artificial neuron learns to split points with a line.",
				[&mch]() { mch.state = STATE::GAME::PERCEPTRON; });
		addMode(menu, "2. Neural Network",
				"Click points of two colours; layers of neurons learn any "
				"shape that separates them.",
				[&mch]() { mch.state = STATE::GAME::NEURALNETWORK; });
		addMode(menu, "3. Digit Recognition (CNN)",
				"Draw a digit and a convolutional network guesses it.",
				[&mch]() { mch.state = STATE::GAME::CNN; });
		addMode(menu, "4. Free Training (your photos)",
				"Train a CNN on any photos, one folder per class. Starts "
				"with cats and dogs.",
				[&mch]() { mch.state = STATE::GAME::FREETRAINING; });
		const float half = (MODE_BUTTON_SIZE.x - BUTTON_SPACING) / 2.0f;
		FlexBox	   &row =
			menu.add<FlexBox>("", raylib::Vector2(), FlexBox::Direction::Row,
							  0.0f, BUTTON_SPACING);
		row.add<Button>(
			"Settings", [&mch]() { mch.state = STATE::MENU::SETTING; },
			raylib::Vector2(half, 36));
		row.add<Button>(
			"Exit", [&mch]() { mch.running = false; },
			raylib::Vector2(half, 36));
		menu.layout();
		built = true;
	}
	return (menu);
}

int handleMainState(Machine &machine) {
	if (IsKeyPressed(KEY_SPACE)) return (STATE::GAME::PERCEPTRON);
	if (IsKeyPressed(KEY_ENTER)) return (STATE::GAME::NEURALNETWORK);
	FlexBox &menu = mainMenu(machine);
	centre(menu);
	menu.update(GetMousePosition(), machine.focus);

	BeginDrawing();
	ClearBackground(RAYWHITE);
	drawTitle("MACHINE LEARNING", "Built from scratch. Pick a model and watch "
								  "it learn.");
	menu.draw();
	drawCentred("Shortcuts: Space opens the Perceptron, Enter the Neural "
				"Network. Esc goes back from any screen.",
				GetScreenHeight() - 30, 14, GRAY);
	DrawFPS(drawFpsPos.x, drawFpsPos.y);
	EndDrawing();
	return (machine.state);
}

int handleMenuState(Machine &machine) {
	switch (machine.state) {
		case STATE::MENU::MAIN:
			machine.state = handleMainState(machine);
			break;
		case STATE::MENU::SETTING:
			machine.state = handleSettingState(machine);
			break;
	}
	return machine.state;
}
