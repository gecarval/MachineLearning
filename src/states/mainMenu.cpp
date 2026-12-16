#include "Checkbox.hpp"
#include "Dropdown.hpp"
#include "FlexBox.hpp"
#include "Machine.hpp"

#include <vector>

constexpr raylib::Vector2 BUTTON_SIZE(200.0f, 50.0f);
constexpr float			  BUTTON_SPACING = 10.0f;
constexpr float			  MENU_PADDING = 0.0f;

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

// Keeps an untitled (so not draggable) box centred under the title.
static void centre(FlexBox &box) {
	const raylib::Vector2 size = box.getSize();
	box.setPosition(raylib::Vector2((GetScreenWidth() - size.x) / 2.0f,
									(GetScreenHeight() - size.y) / 2.0f));
}

static void drawTitle(const char *title) {
	const int fontSize = GetScreenWidth() / 20;
	const int width = MeasureText(title, fontSize);
	DrawText(title, (GetScreenWidth() - width) / 2, 20, fontSize, DARKGREEN);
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
	SetExitKey(KEY_ESCAPE);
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

static FlexBox &mainMenu(Machine &mch) {
	static FlexBox menu("", raylib::Vector2(), FlexBox::Direction::Column,
						MENU_PADDING, BUTTON_SPACING);
	static bool	   built = false;
	if (!built) {
		menu.add<Button>(
			"Perceptron", [&mch]() { mch.state = STATE::GAME::PERCEPTRON; },
			BUTTON_SIZE);
		menu.add<Button>(
			"Neural Network",
			[&mch]() { mch.state = STATE::GAME::NEURALNETWORK; }, BUTTON_SIZE);
		menu.add<Button>(
			"Conv Neural Network", [&mch]() { mch.state = STATE::GAME::CNN; },
			BUTTON_SIZE);
		menu.add<Button>(
			"Settings", [&mch]() { mch.state = STATE::MENU::SETTING; },
			BUTTON_SIZE);
		menu.add<Button>(
			"Exit", [&mch]() { mch.running = false; }, BUTTON_SIZE);
		built = true;
	}
	return (menu);
}

int handleMainState(Machine &machine) {
	SetExitKey(KEY_ESCAPE);
	if (IsKeyPressed(KEY_SPACE)) return (STATE::GAME::PERCEPTRON);
	if (IsKeyPressed(KEY_ENTER)) return (STATE::GAME::NEURALNETWORK);
	FlexBox &menu = mainMenu(machine);
	centre(menu);
	menu.update(GetMousePosition(), machine.focus);

	BeginDrawing();
	ClearBackground(RAYWHITE);
	drawTitle("MAIN MENU");
	menu.draw();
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
