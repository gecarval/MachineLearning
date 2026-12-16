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
	button.setPosition(
		raylib::Vector2(GetScreenWidth() - button.getSize().x - margin, margin));
	return (button);
}

// True while a slider value is being typed: keyboard shortcuts must wait.
bool isTyping(const Machine &machine) {
	return (machine.focus.isKeyboardCaptured());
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
	SetExitKey(KEY_ESCAPE);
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
	raylib::Window window(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE);
	window.SetTargetFPS(FRAME_LIMIT);
	Machine machine;
	initEngine(machine);
	while (machine.running && !window.ShouldClose()) {
		updateState(machine);
	}
	endEngine(machine);
	return (0);
}
