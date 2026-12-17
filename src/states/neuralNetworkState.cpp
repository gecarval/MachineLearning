#include "Checkbox.hpp"
#include "Dropdown.hpp"
#include "FlexBox.hpp"
#include "Label.hpp"
#include "Machine.hpp"
#include "Slider.hpp"

#include <cmath>

// Neural Network Image Grid Map
static RenderTexture2D tmp;
static bool			   isTmpLoaded = false;
static const float	   factor = 1.0f;
static const float	   size = 25.0f * factor;
static const float	   imageScale = 15.0f / factor;

// Neural Network TrainData
Camera3D camera = {(Vector3){12.0f, 17.0f, 12.0f}, (Vector3){0.0f, 7.0f, 0.0f},
				   (Vector3){0.0f, 1.0f, 0.0f}, 45.0f, CAMERA_PERSPECTIVE};
std::vector<std::vector<float>> trainData;
std::vector<std::vector<float>> trainResult;
static const std::size_t		trainLen = 2;
static const std::size_t		resLen = 1;

static void onMouseClick(const unsigned int buttonCode) {
	const Vector2 &mousePos = GetMousePosition();
	const Vector2  padding = {0, (GetScreenHeight() / 2.0f)};
	const Vector2  paddingEnd =
		(Vector2){padding.x + (tmp.texture.width * imageScale),
				  padding.y + (tmp.texture.height * imageScale)};
	if (mousePos.x > padding.x && mousePos.x < paddingEnd.x &&
		mousePos.y > padding.y && mousePos.y < paddingEnd.y) {
		const float mouseX =
			Remap(mousePos.x, padding.x, paddingEnd.x, 0.0f, 1.0f);
		const float mouseY =
			Remap(mousePos.y, padding.y, paddingEnd.y, 0.0f, 1.0f);
		std::vector<float> data;
		std::vector<float> res;
		data.push_back(mouseX);
		data.push_back(mouseY);
		if (MOUSE_BUTTON_LEFT == buttonCode) {
			res.push_back(1.0f);
		} else {
			res.push_back(0.0f);
		}
		trainData.push_back(data);
		trainResult.push_back(res);
	}
}

static const char *SAVE_FILE = "NeuralNetwork.json";

static void setLearnRate(Machine &machine, std::size_t index) {
	machine.NN.setLearnRate(learnRates()[index]);
	notify(machine, TextFormat("Learning rate: %g", learnRates()[index]));
}

static std::size_t learnRateIndex(const Machine &machine) {
	return (learnRateIndex(machine.NN.getLearnRate()));
}

// Shape chosen in the design panel; applied by Build.
struct Design {
	float		layers = 3.0f;
	float		neurons = 6.0f;
	std::size_t hidden = 0;
	std::size_t output = 0;
};

static Design design;

static Design designOf(const NeuralNetwork &nn) {
	return (Design{static_cast<float>(nn.getHiddenLayerLength()),
				   static_cast<float>(nn.getNumberOfHiddenNodes()),
				   activationIndex(nn.getHiddenActivationName()),
				   activationIndex(nn.getOutputActivationName())});
}

static bool designPending(const Machine &machine) {
	const Design current = designOf(machine.NN);
	return (current.layers != design.layers ||
			current.neurons != design.neurons ||
			current.hidden != design.hidden || current.output != design.output);
}

static NeuralNetwork makeNetwork(const Design &d, float learnRate) {
	NeuralNetwork nn(trainLen, static_cast<std::size_t>(d.neurons), resLen,
					 static_cast<std::size_t>(d.layers));
	nn.setLearnRate(learnRate);
	nn.setHiddenLayerActivation(activations()[d.hidden].name);
	nn.setOutputLayerActivation(activations()[d.output].name);
	return (nn);
}

static std::size_t weightCount(const Design &d) {
	const std::size_t layers = static_cast<std::size_t>(d.layers);
	const std::size_t n = static_cast<std::size_t>(d.neurons);
	return ((trainLen + 1) * n + (layers - 1) * (n + 1) * n + (n + 1) * resLen);
}

// Pauses training (the panel's "Train" checkbox).
static bool training = true;

static void undoPoint(Machine &machine) {
	if (trainData.empty()) return notify(machine, "No points to undo");
	trainData.pop_back();
	trainResult.pop_back();
}

static void clearPoints(Machine &machine) {
	trainData.clear();
	trainResult.clear();
	notify(machine, "All points removed");
}

static void resetNetwork(Machine &machine) {
	machine.NN = makeNetwork(designOf(machine.NN), machine.NN.getLearnRate());
	notify(machine, "Network reset to random weights");
}

static void buildNetwork(Machine &machine) {
	machine.NN = makeNetwork(design, machine.NN.getLearnRate());
	notify(machine, TextFormat("New network: %d hidden layer(s) of %d, %s / %s",
							   static_cast<int>(design.layers),
							   static_cast<int>(design.neurons),
							   activations()[design.hidden].name,
							   activations()[design.output].name));
}

static void saveNetwork(Machine &machine) {
	try {
		NeuralNetwork::serialize(machine.NN, SAVE_FILE);
		notify(machine, TextFormat("Network saved to %s", SAVE_FILE));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Save failed: %s", error.what()), true);
	}
}

static void loadNetwork(Machine &machine) {
	if (!std::filesystem::exists(SAVE_FILE))
		return notify(machine,
					  TextFormat("No saved network yet (%s): press Save first",
								 SAVE_FILE),
					  true);
	try {
		machine.NN = NeuralNetwork::deserialize(SAVE_FILE);
		design = designOf(machine.NN);
		notify(machine, TextFormat("Network loaded from %s", SAVE_FILE));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Load failed: %s", error.what()), true);
	}
}

static FlexBox &designPanel(Machine &machine) {
	constexpr float			  width = 260.0f;
	constexpr raylib::Vector2 buttonSize(width, 26.0f);
	static FlexBox			  panel("Network design", raylib::Vector2(),
									FlexBox::Direction::Column, 8.0f, 6.0f);
	static bool				  built = false;
	if (built) return (panel);
	panel.add<Label>("Inputs: 2 (the x and y of a spot). Output: 1 (1 = red, "
					 "0 = green).",
					 width);
	panel.add<Slider>(
		"Hidden layers", 1.0f, 8.0f, 1.0f, [] { return design.layers; },
		[](float value) { design.layers = value; }, raylib::Vector2(width, 36));
	panel.add<Slider>(
		"Neurons per hidden layer", 1.0f, 16.0f, 1.0f,
		[] { return design.neurons; },
		[](float value) { design.neurons = value; },
		raylib::Vector2(width, 36));
	panel.add<Dropdown>(
		"Hidden activation", activationNames(), [] { return design.hidden; },
		[](std::size_t index) { design.hidden = index; },
		raylib::Vector2(width, 44));
	panel.add<Dropdown>(
		"Output activation", activationNames(), [] { return design.output; },
		[](std::size_t index) { design.output = index; },
		raylib::Vector2(width, 44));
	panel.add<Label>(
		[&machine] {
			return (std::string(TextFormat("%zu weights and biases. ",
										   weightCount(design))) +
					(designPending(machine) ? "Press Build to use this design."
											: "This is the network in use."));
		},
		width, 2);
	panel.add<Button>(
		"Build (starts from random weights)",
		[&machine] { buildNetwork(machine); }, buttonSize);
	panel.add<Button>("Close", [] { panel.setVisible(false); }, buttonSize);
	panel.layout();
	panel.setVisible(false);
	built = true;
	return (panel);
}

static void openDesign(Machine &machine) {
	design = designOf(machine.NN);
	designPanel(machine).setVisible(true);
}

static void inputHandler(Machine &machine, bool mouseOverUI) {
	if (!IsWindowFocused() || isTyping(machine)) {
		return;
	}
	if (IsKeyDown(KEY_LEFT_CONTROL) && IsKeyPressed(KEY_Z)) undoPoint(machine);
	if (IsKeyPressed(KEY_UP))
		setLearnRate(machine, std::min(learnRateIndex(machine) + 1,
									   learnRates().size() - 1));
	if (IsKeyPressed(KEY_DOWN) && learnRateIndex(machine) > 0)
		setLearnRate(machine, learnRateIndex(machine) - 1);
	if (IsKeyPressed(KEY_R)) resetNetwork(machine);
	if (IsKeyPressed(KEY_D)) clearPoints(machine);
	if (IsKeyPressed(KEY_S)) saveNetwork(machine);
	if (IsKeyPressed(KEY_L)) loadNetwork(machine);
	if (IsKeyPressed(KEY_N)) openDesign(machine);
	if (mouseOverUI) return;
	if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
		onMouseClick(MOUSE_BUTTON_LEFT);
	}
	if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) {
		onMouseClick(MOUSE_BUTTON_RIGHT);
	}
}

static std::string pointsText() {
	std::size_t red = 0;
	for (const std::vector<float> &result : trainResult)
		if (result[0] > 0.0f) red++;
	if (trainData.empty()) return "No points yet: click the square";
	return TextFormat("Points: %zu red, %zu green", red,
					  trainData.size() - red);
}

static FlexBox &helpPanel() {
	static FlexBox panel("How to use", raylib::Vector2());
	static bool	   built = false;
	if (!built) {
		fillHelpPanel(
			panel,
			{"Left-click the square at the bottom left to add a red point "
			 "(answer 1); right-click adds a green one (answer 0).",
			 "The network trains on your points all the time. The square's "
			 "shading is its answer for every spot: white means red, black "
			 "means green. The 3D view shows the same answer as a surface.",
			 "Unlike the perceptron it can learn curved borders: try a red "
			 "cluster surrounded by green points.",
			 "Learning too slowly? Raise the learning rate. Jumping around? "
			 "Lower it.",
			 "Design (N) changes the shape: hidden layers, neurons and the "
			 "activation functions. Try Tanh or Sigmoid hidden layers, or a "
			 "single neuron to see what it cannot learn."});
		built = true;
	}
	return (panel);
}

static FlexBox &controlPanel(Machine &machine) {
	constexpr float			  width = 240.0f;
	constexpr raylib::Vector2 buttonSize(width, 26.0f);
	static FlexBox			  panel("Neural Network", raylib::Vector2(),
									FlexBox::Direction::Column, 8.0f, 6.0f);
	static bool				  built = false;
	if (!built) {
		panel.add<Label>([] { return pointsText(); }, width);
		panel.add<Checkbox>(
			"Train", [] { return training; },
			[](bool value) { training = value; }, raylib::Vector2(width, 22));
		panel.add<Dropdown>(
			"Learning rate (Up / Down)", learnRateNames(),
			[&machine] { return learnRateIndex(machine); },
			[&machine](std::size_t index) { setLearnRate(machine, index); },
			raylib::Vector2(width, 44));
		FlexBox &edit = panel.add<FlexBox>("", raylib::Vector2(),
										   FlexBox::Direction::Row, 0.0f, 6.0f);
		const raylib::Vector2 half((width - 6.0f) / 2.0f, buttonSize.y);
		edit.add<Button>(
			"Undo (Ctrl+Z)", [&machine] { undoPoint(machine); }, half);
		edit.add<Button>(
			"Clear (D)", [&machine] { clearPoints(machine); }, half);
		edit.layout();
		FlexBox &shape = panel.add<FlexBox>(
			"", raylib::Vector2(), FlexBox::Direction::Row, 0.0f, 6.0f);
		shape.add<Button>(
			"Reset (R)", [&machine] { resetNetwork(machine); }, half);
		shape.add<Button>(
			"Design (N)", [&machine] { openDesign(machine); }, half);
		shape.layout();
		FlexBox &files = panel.add<FlexBox>(
			"", raylib::Vector2(), FlexBox::Direction::Row, 0.0f, 6.0f);
		files.add<Button>(
			"Save (S)", [&machine] { saveNetwork(machine); }, half);
		files.add<Button>(
			"Load (L)", [&machine] { loadNetwork(machine); }, half);
		files.layout();
		panel.add<Label>("Diagram: green lines are positive weights, red "
						 "negative; yellow numbers are biases.",
						 width);
		panel.add<Button>(
			"Help", [] { helpPanel().setVisible(true); }, buttonSize);
		panel.layout();
		built = true;
	}
	return (panel);
}

void DrawNeuralNetwork(const NeuralNetwork &nn, float screenWidth,
					   float screenHeight) {
	// Colors
	static const Color inputColor = BLUE;
	static const Color hiddenColor = GREEN;
	static const Color outputColor = RED;
	static const Color lineColorPositive = {
		0, 255, 0, 100}; // Semi-transparent green for positive weights
	static const Color lineColorNegative = {
		255, 0, 0, 100}; // Semi-transparent red for negative weights
	static const Color textColor = WHITE;
	static const Color biasColor = YELLOW;

	// Calculate number of layers and max nodes for dynamic scaling
	size_t totalLayers =
		nn.getHiddenLayerLength() + 2; // Input + hidden layers + output
	size_t inputNodes = nn.getNumberOfInputsNodes();
	size_t hiddenNodes = nn.getNumberOfHiddenNodes();
	size_t outputNodes = nn.getNumberOfOutputsNodes();
	size_t maxNodesPerLayer = std::max({inputNodes, hiddenNodes, outputNodes});

	// Layout parameters (fully dynamic based on layers and nodes)
	const float usableHeight = screenHeight * 0.9f;
	const float usableWidth = screenWidth * 0.9f;
	const float nodeSpacing = (maxNodesPerLayer > 1)
								  ? usableHeight / (maxNodesPerLayer - 1)
								  : usableHeight * 0.5f;
	const float layerSpacing = (totalLayers > 1)
								   ? usableWidth / (totalLayers - 1)
								   : usableWidth * 0.5f;
	const float nodeRadius = std::min(screenWidth, screenHeight) * 0.015f;
	const float weightMaxThickness = nodeRadius * 0.10f;
	const float weightMinThickness = nodeRadius * 0.02f;
	const float maxWeight = 2.0f;
	const float textSize = nodeRadius * 1.5f;
	const float biasTextSize = textSize * 0.75f;
	const float biasCircleRadius = nodeRadius * 0.25f;

	// Remap function for weight thickness (logarithmic scaling)
	auto remapWeightToThickness = [&](float weight) -> float {
		float absWeight = std::abs(weight);
		// Logarithmic scaling: thickness = min + (max - min) * log(1 +
		// absWeight) / log(1 + maxWeight)
		float normalized =
			std::log1p(absWeight) /
			std::log1p(maxWeight); // log1p for stability with small values
		return weightMinThickness +
			   (weightMaxThickness - weightMinThickness) * normalized;
	};

	// Initial xOffset for first layer
	float xOffset = layerSpacing * 0.2f;

	// Store node positions for drawing connections
	std::vector<std::vector<Vector2>> nodePositions(totalLayers);

	// Draw input layer
	float yStart = screenHeight * 0.5f - (inputNodes - 1) * nodeSpacing * 0.5f;
	nodePositions[0].resize(inputNodes);
	for (size_t i = 0; i < inputNodes; ++i) {
		nodePositions[0][i] = {xOffset, yStart + i * nodeSpacing};
		DrawCircleV(nodePositions[0][i], nodeRadius, inputColor);
	}
	xOffset += layerSpacing;

	// Draw hidden layers (assuming uniform hidden layer size)
	for (size_t layer = 0; layer < nn.getHiddenLayerLength(); ++layer) {
		yStart = screenHeight * 0.5f - (hiddenNodes - 1) * nodeSpacing * 0.5f;
		nodePositions[layer + 1].resize(hiddenNodes);
		for (size_t i = 0; i < hiddenNodes; ++i) {
			nodePositions[layer + 1][i] = {xOffset, yStart + i * nodeSpacing};
			DrawCircleV(nodePositions[layer + 1][i], nodeRadius, hiddenColor);
		}
		xOffset += layerSpacing;
	}

	// Draw output layer
	yStart = screenHeight * 0.5f - (outputNodes - 1) * nodeSpacing * 0.5f;
	nodePositions[totalLayers - 1].resize(outputNodes);
	for (size_t i = 0; i < outputNodes; ++i) {
		nodePositions[totalLayers - 1][i] = {xOffset, yStart + i * nodeSpacing};
		DrawCircleV(nodePositions[totalLayers - 1][i], nodeRadius, outputColor);
	}

	// Draw weights (lines between layers)
	for (size_t layer = 0; layer < nn.getHiddenLayerLength() + 1; ++layer) {
		const DMatrix &weights = nn.getWeightAt(layer);
		for (size_t i = 0; i < weights.getRowLength(); ++i) {
			for (size_t j = 0; j < weights.getColLength(); ++j) {
				Vector2 start = nodePositions[layer][j];
				Vector2 end = nodePositions[layer + 1][i];
				float	weight = weights.getValue(i, j);
				float	thickness = remapWeightToThickness(weight);
				Color	lineColor =
					weight >= 0 ? lineColorPositive : lineColorNegative;
				DrawLineEx(start, end, thickness, lineColor);
			}
		}
	}

	// Draw biases (as small circles and labels near nodes)
	for (size_t layer = 0; layer < nn.getHiddenLayerLength() + 1; ++layer) {
		const DMatrix &biases = nn.getBiasAt(layer);
		for (size_t i = 0; i < biases.getRowLength(); ++i) {
			Vector2 nodePos = nodePositions[layer + 1][i];
			float	bias = biases.getValue(i, 0);
			DrawCircleV({nodePos.x + nodeRadius + nodeRadius * 0.5f, nodePos.y},
						biasCircleRadius, biasColor);
			DrawText(TextFormat("%.2f", bias),
					 nodePos.x + nodeRadius + nodeRadius * 0.75f,
					 nodePos.y - nodeRadius * 0.25f, biasTextSize, textColor);
		}
	}
}

void trainMachineNeuralNetwork(Machine &machine) {
	const int				  samples = trainData.size();
	const int				  randomIndex = GetRandomValue(0, samples - 1);
	const std::vector<float> &train(trainData[randomIndex]);
	const std::vector<float> &res(trainResult[randomIndex]);
	machine.NN.train(train, res);
}

void renderMap(Machine &machine) {
	if (!isTmpLoaded) {
		tmp = LoadRenderTexture(size, size);
		isTmpLoaded = true;
	}
	BeginTextureMode(tmp);
	for (int y = 0; y < size; y++) {
		for (int x = 0; x < size; x++) {
			const std::vector<float> input = {Remap(x, 0, size, 0, 1.0f),
											  Remap(y, 0, size, 1.0f, 0)};
			const std::vector<float> output = machine.NN.feedForward(input);
			const unsigned char		 alpha = static_cast<unsigned char>(
				Remap(std::clamp(output[0], 0.0f, 1.0f), 0, 1, 0, 255));
			const Color gridColor = (Color){alpha, alpha, alpha, 255};
			DrawPixel(x, y, gridColor);
		}
	}
	EndTextureMode();
}

void renderPoints(void) {
	const Vector2 padding = {0, (GetScreenHeight() / 2.0f)};
	const Vector2 paddingEnd =
		(Vector2){padding.x + (tmp.texture.width * imageScale),
				  padding.y + (tmp.texture.height * imageScale)};
	static const Vector3 mapPos = (Vector3){-2, 0, -2};
	static const Vector3 cubPos = (Vector3){0, 2, 0};
	static const Vector3 mapSize = (Vector3){4, 4, 4};
	const Image			 mapImage = LoadImageFromTexture(tmp.texture);
	const Mesh			 mapMesh = GenMeshHeightmap(mapImage, mapSize);
	const Model			 mapModel = LoadModelFromMesh(mapMesh);

	mapModel.materials[0].maps[MATERIAL_MAP_DIFFUSE].texture = tmp.texture;
	BeginMode3D(camera);
	DrawModel(mapModel, mapPos, 1.0f, BLUE);
	DrawGrid(5, 1.0f);
	DrawCubeWires(cubPos, 4, 4, 4, RED);
	EndMode3D();
	DrawTextureEx(tmp.texture, (Vector2){0, GetScreenHeight() / 2.0f}, 0,
				  imageScale, WHITE);

	static const float radius = 2.0f;
	static const Color color1 = RED;
	static const Color color2 = GREEN;
	for (size_t i = 0; i < trainData.size(); i++) {
		const float pointX =
			Remap(trainData[i][0], 0.0f, 1.0f, padding.x, paddingEnd.x);
		const float pointY =
			Remap(trainData[i][1], 0.0f, 1.0f, padding.y, paddingEnd.y);
		const Vector2 center = {pointX, pointY};
		if (trainResult[i][0] > 0.0f) {
			DrawCircleV(center, radius, color1);
		} else {
			DrawCircleV(center, radius, color2);
		}
	}
	UnloadImage(mapImage);
	UnloadModel(mapModel);
}

int handleNeuralNetworkState(Machine &machine) {
	if (!isTyping(machine) && IsKeyPressed(KEY_ESCAPE))
		return (STATE::MENU::MAIN);
	FlexBox			  &panel = controlPanel(machine);
	FlexBox			  &help = helpPanel();
	FlexBox			  &designer = designPanel(machine);
	static PanelAnchor designAnchor;
	static PanelAnchor panelAnchor;
	static PanelAnchor helpAnchor;
	panelAnchor.apply(panel, [](raylib::Vector2 size) {
		return raylib::Vector2(GetScreenWidth() - size.x - 10.0f,
							   GetScreenHeight() - size.y - 10.0f);
	});
	// Left of the control panel, so neither hides the other.
	helpAnchor.apply(help, [&panel](raylib::Vector2 size) {
		return raylib::Vector2(
			std::max(10.0f,
					 GetScreenWidth() - panel.getSize().x - size.x - 20.0f),
			52.0f);
	});
	designAnchor.apply(designer, [&panel](raylib::Vector2 size) {
		return raylib::Vector2(
			std::max(10.0f,
					 GetScreenWidth() - panel.getSize().x - size.x - 20.0f),
			GetScreenHeight() - size.y - 10.0f);
	});
	Button				 &back = backButton(machine);
	const raylib::Vector2 mouse = GetMousePosition();
	bool				  mouseOverUI = back.update(mouse, machine.focus);
	if (designer.update(mouse, machine.focus)) mouseOverUI = true;
	if (help.update(mouse, machine.focus)) mouseOverUI = true;
	if (panel.update(mouse, machine.focus)) mouseOverUI = true;
	inputHandler(machine, mouseOverUI);
	static const int trainLoop = 100;
	if (training && !trainData.empty()) {
		for (int i = 0; i < trainLoop; i++) {
			trainMachineNeuralNetwork(machine);
		}
	}
	UpdateCamera(&camera, CAMERA_ORBITAL);
	renderMap(machine);
	BeginDrawing();
	ClearBackground(BLACK);
	renderPoints();
	DrawNeuralNetwork(machine.NN, GetScreenWidth(), GetScreenHeight() / 2.0f);
	// Caption on the clickable square, the one place input goes.
	const char *caption = "Click: left = red, right = green";
	const int	captionX = 6;
	const int	captionY = GetScreenHeight() / 2 + 6;
	DrawRectangle(captionX - 4, captionY - 3, MeasureText(caption, 14) + 8, 20,
				  Fade(BLACK, 0.7f));
	DrawText(caption, captionX, captionY, 14, WHITE);
	panel.draw();
	panel.drawOverlay();
	help.draw();
	designer.draw();
	designer.drawOverlay();
	back.draw();
	drawNotice(machine);
	DrawFPS(drawFpsPos.x, drawFpsPos.y);
	EndDrawing();
	return (machine.state);
}
