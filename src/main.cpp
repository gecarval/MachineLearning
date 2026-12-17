#include "Label.hpp"
#include "Machine.hpp"
#include "Window.hpp"

// Line Settings
static const Line initialLine = {500.0f, 0.5f, -200.0f};

float calcDeclive(float m, float x, float d) {
	return (m * x + d);
}

// Top-right "Back" button shared by the screens. The caller updates it with
// machine.focus and draws it.
Button &backButton(Machine &machine) {
	constexpr float margin = 10.0f;
	static Button	button(
		"Back", [&machine]() { machine.state = STATE::MENU::MAIN; },
		raylib::Vector2(100, 32));
	button.setPosition(raylib::Vector2(
		GetScreenWidth() - button.getSize().x - margin, margin));
	return (button);
}

// True while a slider value is being typed: keyboard shortcuts must wait.
bool isTyping(const Machine &machine) {
	return (machine.focus.isKeyboardCaptured());
}

// Feedback for an action (saved, loaded, failed...), shown for a few seconds
// by drawNotice() and also written to the log.
void notify(Machine &machine, const std::string &text, bool error) {
	constexpr double duration = 4.0;
	machine.notice = Notice{text, error, GetTime() + duration};
	TraceLog(error ? LOG_WARNING : LOG_INFO, "%s", text.c_str());
}

void drawNotice(const Machine &machine) {
	const Notice &notice = machine.notice;
	if (GetTime() >= notice.until) return;
	constexpr int	fontSize = 18;
	constexpr float padding = 12.0f;
	const float		fade =
		static_cast<float>(std::min(1.0, (notice.until - GetTime()) / 0.5));
	const float				width = MeasureText(notice.text.c_str(), fontSize);
	const raylib::Rectangle box((GetScreenWidth() - width) / 2.0f - padding,
								GetScreenHeight() - 64.0f - padding,
								width + 2 * padding, fontSize + 2 * padding);
	const raylib::Color		background = notice.error
											 ? raylib::Color(150, 40, 40, 235)
											 : raylib::Color(30, 30, 38, 235);
	DrawRectangleRounded(box, 0.3f, 8, Fade(background, fade));
	DrawText(notice.text.c_str(), static_cast<int>(box.x + padding),
			 static_cast<int>(box.y + padding), fontSize, Fade(WHITE, fade));
}

// Fills a titled "How to use" panel: paragraphs, then a "Got it" button that
// hides it. Screens show it on the first visit and from their Help button.
void fillHelpPanel(FlexBox &panel, const std::vector<std::string> &paragraphs) {
	constexpr float width = 320.0f;
	for (const std::string &paragraph : paragraphs)
		panel.add<Label>(paragraph, width);
	panel.add<Button>(
		"Got it", [&panel] { panel.setVisible(false); },
		raylib::Vector2(width, 28));
}

const std::vector<float> &learnRates() {
	static const std::vector<float> rates = {
		0.000001f, 0.00001f, 0.0001f, 0.001f, 0.01f, 0.1f, 1.0f};
	return (rates);
}

std::vector<std::string> learnRateNames() {
	std::vector<std::string> names;
	for (float rate : learnRates()) names.push_back(TextFormat("%g", rate));
	return (names);
}

// Closest offered rate on a log scale.
std::size_t learnRateIndex(float rate) {
	const float current = std::log10(rate);
	std::size_t best = 0;
	for (std::size_t i = 1; i < learnRates().size(); i++)
		if (std::abs(std::log10(learnRates()[i]) - current) <
			std::abs(std::log10(learnRates()[best]) - current))
			best = i;
	return (best);
}

std::vector<std::string> activationNames() {
	std::vector<std::string> names;
	for (const Activation &activation : activations())
		names.push_back(activation.name);
	return (names);
}

std::size_t activationIndex(const std::string &name) {
	for (std::size_t i = 0; i < activations().size(); i++)
		if (name == activations()[i].name) return (i);
	return (0);
}

// Label every point as above (1) or below (-1) the target line.
void updateDesired(Machine &machine) {
	for (size_t i = 0; i < machine.points.size(); i++) {
		const float lineY =
			calcDeclive(machine.line.m, machine.points[i].x, machine.line.d);
		machine.desired[i] = machine.points[i].y > lineY ? 1.0f : -1.0f;
	}
}

Vector2 createVector2(const float x, const float y) {
	return ((Vector2){x, y});
}

Rectangle createRectangle(const Vector2 &pos, const Vector2 &size) {
	return ((Rectangle){pos.x, pos.y, size.x, size.y});
}

void initPoints(Machine &machine) {
	static const unsigned int initialPointAmount = 2000;
	machine.points.resize(initialPointAmount);
	machine.desired.resize(initialPointAmount);
	for (size_t i = 0; i < initialPointAmount; i++) {
		const float randXPos =
			GetRandomValue(-GetScreenWidth(), GetScreenWidth());
		const float randYPos =
			GetRandomValue(-GetScreenHeight(), GetScreenHeight());
		machine.points[i] = createVector2(randXPos, randYPos);
		const float lineY = calcDeclive(initialLine.m, randXPos, initialLine.d);
		machine.desired[i] = machine.points[i].y > lineY ? 1.0f : -1.0f;
	}
}

// Window Settings
constexpr char		   WINDOW_TITLE[] = "Machine Learning";
constexpr unsigned int WINDOW_WIDTH = 1280;
constexpr unsigned int WINDOW_HEIGHT = 720;
constexpr unsigned int FRAME_LIMIT = 120;

void initEngine(Machine &machine) {
	// Camera2D Settings
	const Vector2 screenMiddle =
		createVector2(WINDOW_WIDTH / 2.0f, WINDOW_HEIGHT / 2.0f);
	machine.camera = raylib::Camera2D(screenMiddle, screenMiddle);
	// Neural Network Settings (for binary classification)
	constexpr unsigned int NN_INPUT_NODES = 2;
	constexpr unsigned int NN_HIDDEN_NODES = 6;
	constexpr unsigned int NN_OUTPUT_NODES = 1;
	constexpr unsigned int NN_HIDDEN_LAYERS = 3;
	constexpr float		   NN_LEARNING_RATE = 0.0001f;
	machine.NN = NeuralNetwork(NN_INPUT_NODES, NN_HIDDEN_NODES, NN_OUTPUT_NODES,
							   NN_HIDDEN_LAYERS);
	machine.NN.setLearnRate(NN_LEARNING_RATE);
	machine.NN.setHiddenLayerActivation(LeakyReLU, DLeakyReLU);
	machine.NN.setOutputLayerActivation(Sigmoid, DSigmoid);
	// CNN Settings (for digit recognition - 10 classes)
	constexpr unsigned int CANVAS_WIDTH = 28;
	constexpr unsigned int CANVAS_HEIGHT = 28;
	constexpr unsigned int CNN_FILTERS = 8;
	constexpr unsigned int CNN_CONV_LAYERS = 1;
	constexpr unsigned int CNN_KERNEL_SIZE = 5;
	constexpr unsigned int CNN_HIDDEN_NODES = 128;
	constexpr unsigned int CNN_OUTPUT_NODES = 10; // Digits 0-9
	constexpr unsigned int CNN_HIDDEN_LAYERS_LEN = 1;
	constexpr float		   CNN_LEARNING_RATE = 0.01f;
	constexpr float		   CNN_CONVLEARNING_RATE = 0.001f;
	machine.CNN =
		ConvNeuralNetwork(CANVAS_WIDTH, CANVAS_HEIGHT, CNN_FILTERS,
						  CNN_CONV_LAYERS, CNN_KERNEL_SIZE, CNN_HIDDEN_NODES,
						  CNN_OUTPUT_NODES, CNN_HIDDEN_LAYERS_LEN);
	machine.CNN.getClassifier().setLearnRate(CNN_LEARNING_RATE);
	machine.CNN.setConvLearnRate(CNN_CONVLEARNING_RATE);
	// Initialize state and line
	machine.state = STATE::MENU::MAIN;
	machine.line = initialLine;
	// Initialize points for perceptron
	initPoints(machine);
	TraceLog(LOG_INFO, "Engine initialized successfully");
}

void updateState(Machine &machine) {
	// Esc means "back" on every screen; only Exit or the window closes the app.
	SetExitKey(KEY_NULL);
	switch (machine.state) {
		case STATE::MENU::MAIN:
		case STATE::MENU::SETTING:
			machine.state = handleMenuState(machine);
			break;
		case STATE::GAME::PERCEPTRON:
			machine.state = handlePerceptronState(machine);
			break;
		case STATE::GAME::NEURALNETWORK:
			machine.state = handleNeuralNetworkState(machine);
			break;
		case STATE::GAME::CNN:
			machine.state = handleCNNState(machine);
			break;
		case STATE::GAME::FREETRAINING:
			machine.state = handleFreeTrainingState(machine);
			break;
		default:
			TraceLog(LOG_WARNING, "Unknown state: %d, returning to main menu",
					 machine.state);
			machine.state = STATE::MENU::MAIN;
			break;
	}
}

void endEngine(Machine &machine) {
	machine.points.clear();
	machine.desired.clear();
	TraceLog(LOG_INFO, "Engine shutdown complete");
}

int main(void) {
	// Seed random number generators
	const std::time_t  now = std::time(nullptr);
	std::tm			  *localTime = std::localtime(&now);
	const unsigned int seed = static_cast<unsigned int>(
		localTime->tm_sec + localTime->tm_min * 60 + localTime->tm_hour * 3600);
	std::srand(seed);
	SetRandomSeed(seed);
	// Initialize and run. The window is declared first so it closes last.
	SetTraceLogLevel(LOG_WARNING);
	raylib::Window window(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE,
						  FLAG_WINDOW_RESIZABLE);
	window.SetTargetFPS(FRAME_LIMIT);
	SetWindowMinSize(800, 600); // smallest entry in Settings
	Machine machine;
	initEngine(machine);
	while (machine.running && !window.ShouldClose()) {
		updateState(machine);
	}
	endEngine(machine);
	return (0);
}
