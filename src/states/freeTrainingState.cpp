#include "Dropdown.hpp"
#include "FlexBox.hpp"
#include "ImageDataset.hpp"
#include "Label.hpp"
#include "Machine.hpp"
#include "NetworkDesign.hpp"
#include "Slider.hpp"

#include <cmath>
#include <fstream>
#include <numeric>
#include <random>

namespace {

constexpr char		  DATA_FOLDER[] = "traindata_free";
constexpr char		  MODEL_FILE[] = "FreeCNN.json";
constexpr char		  CLASSES_FILE[] = "FreeCNN.classes.json";
constexpr std::size_t NONE = static_cast<std::size_t>(-1);

const std::vector<std::size_t> INPUT_SIZES = {64, 96, 128};

struct Settings {
	std::size_t inputIndex = 0; // 64x64
	float		perClass = 300.0f;
	float		epochs = 3.0f;
};

CNNDesign photoDesign() {
	CNNDesign design;
	design.neurons = 64.0f;
	return design;
}

struct FreeState {
	Settings				 settings;
	CNNDesign				 design = photoDesign();
	ImageDataset			 data;
	bool					 scanned = false;
	ConvNeuralNetwork		 cnn;
	bool					 hasNetwork = false;
	std::vector<std::string> classes; // the network's class names
	double					 msPerImage = 0.0;
	std::vector<float>		 epochAccuracy; // on the validation photos
	Texture2D				 photo{};
	Texture2D				 seen{};
	std::string				 photoPath;
	std::size_t				 photoLabel = NONE; // NONE: a dropped photo
	std::vector<float>		 predictions;
};

FreeState state;

// Per-image standardisation: with raw 0..1 pixels the network stayed at
// chance (50%) on cats vs dogs.
std::vector<float> prepare(std::vector<float> pixels) {
	float mean = 0.0f;
	for (float value : pixels) mean += value;
	mean /= pixels.size();
	float variance = 0.0f;
	for (float value : pixels) variance += (value - mean) * (value - mean);
	const float deviation = std::sqrt(variance / pixels.size()) + 1e-5f;
	for (float &value : pixels) value = (value - mean) / deviation;
	return pixels;
}

std::size_t inputSize() {
	return INPUT_SIZES[state.settings.inputIndex];
}

std::size_t argmax(const std::vector<float> &values) {
	return std::max_element(values.begin(), values.end()) - values.begin();
}

std::vector<float> oneHot(std::size_t label, std::size_t count) {
	std::vector<float> target(count, 0.0f);
	target[label] = 1.0f;
	return target;
}

bool networkMatchesData() {
	return state.hasNetwork && state.data.isLoaded() &&
		   state.classes == state.data.classes() &&
		   state.cnn.getInputWidth() == state.data.inputSize();
}

void measureSpeed() {
	const std::size_t  size = state.cnn.getInputWidth();
	std::vector<float> input(size * size, 0.5f);
	ConvNeuralNetwork  probe = state.cnn; // don't train the real one
	const double	   start = GetTime();
	constexpr int	   steps = 3;
	for (int i = 0; i < steps; ++i)
		probe.train(input, oneHot(0, state.classes.size()));
	state.msPerImage = (GetTime() - start) * 1000.0 / steps;
}

bool buildNetwork(Machine &machine) {
	const CNNDesign &d = state.design;
	if (d.pooledSide(inputSize()) == 0) {
		notify(machine, d.describe(inputSize(), state.data.classes().size()),
			   true);
		return false;
	}
	state.classes = state.data.classes();
	state.cnn = d.build(inputSize(), state.classes.size());
	state.hasNetwork = true;
	state.epochAccuracy.clear();
	measureSpeed();
	notify(machine, TextFormat("New network: %zux%zu input, %zu classes",
							   inputSize(), inputSize(), state.classes.size()));
	return true;
}

void startLoading() {
	state.scanned = state.data.scan(
		DATA_FOLDER, static_cast<std::size_t>(state.settings.perClass),
		inputSize());
}

void showPhoto(const std::string &path, std::size_t label, Machine &machine) {
	Image image = LoadImage(path.c_str());
	if (image.data == nullptr)
		return notify(machine, "Could not open " + path, true);
	if (state.photo.id) UnloadTexture(state.photo);
	if (state.seen.id) UnloadTexture(state.seen);
	state.photo = LoadTextureFromImage(image);
	SetTextureFilter(state.photo, TEXTURE_FILTER_BILINEAR);
	const std::size_t size =
		state.hasNetwork ? state.cnn.getInputWidth() : inputSize();
	const std::vector<float> pixels = ImageDataset::toInput(image, size);
	UnloadImage(image);

	Image view = GenImageColor(size, size, BLACK);
	for (std::size_t y = 0; y < size; ++y)
		for (std::size_t x = 0; x < size; ++x) {
			const unsigned char v =
				static_cast<unsigned char>(pixels[y * size + x] * 255.0f);
			ImageDrawPixel(&view, x, y, Color{v, v, v, 255});
		}
	state.seen = LoadTextureFromImage(view);
	UnloadImage(view);

	state.photoPath = path;
	state.photoLabel = label;
	state.predictions.clear();
	if (state.hasNetwork)
		state.predictions = state.cnn.feedForward(prepare(pixels));
}

void showRandomTestPhoto(Machine &machine) {
	const auto &photos = state.data.validation();
	if (photos.empty()) return notify(machine, "Load a dataset first", true);
	const auto &sample = photos[GetRandomValue(0, photos.size() - 1)];
	showPhoto(sample.path, sample.label, machine);
}

float validationAccuracy() {
	const auto &photos = state.data.validation();
	if (photos.empty()) return 0.0f;
	std::size_t right = 0;
	for (const auto &sample : photos)
		right += argmax(state.cnn.feedForward(prepare(sample.pixels))) ==
				 sample.label;
	return static_cast<float>(right) / photos.size();
}

struct Progress {
	int			epoch = 0;
	int			epochs = 0;
	std::size_t image = 0;
	std::size_t images = 0;
	std::size_t right = 0; // this epoch, guessed before learning each photo
	double		started = 0.0;
	std::size_t done = 0;
	std::size_t total = 0;
};

void drawProgress(const Progress &p, const ImageDataset::Sample &sample,
				  std::size_t guess, Button &cancel, Focus &focus) {
	BeginDrawing();
	ClearBackground(RAYWHITE);
	const int x = 40;
	DrawText(TextFormat("Training: epoch %d of %d", p.epoch, p.epochs), x, 30,
			 28, BLACK);
	const float		share = static_cast<float>(p.done) / p.total;
	const Rectangle bar = {static_cast<float>(x), 80,
						   static_cast<float>(GetScreenWidth() - 2 * x), 24};
	const double	elapsed = GetTime() - p.started;
	const double	left = p.done ? elapsed / p.done * (p.total - p.done) : 0;
	DrawRectangleRec(bar, LIGHTGRAY);
	DrawRectangleRec({bar.x, bar.y, bar.width * share, bar.height}, DARKBLUE);
	DrawRectangleLinesEx(bar, 1, DARKGRAY);
	DrawText(TextFormat("Photo %zu of %zu   |   about %.0f s left", p.image,
						p.images, left),
			 x, 114, 18, DARKGRAY);
	DrawText(TextFormat("Guessed right this epoch (before learning each "
						"photo): %.1f%%",
						p.image ? 100.0f * p.right / p.image : 0.0f),
			 x, 140, 18, DARKGRAY);

	const std::size_t size = state.cnn.getInputWidth();
	const int		  scale = static_cast<int>(192 / size) + 1;
	for (std::size_t py = 0; py < size; ++py)
		for (std::size_t px = 0; px < size; ++px) {
			const unsigned char v = static_cast<unsigned char>(
				sample.pixels[py * size + px] * 255.0f);
			DrawRectangle(x + px * scale, 180 + py * scale, scale, scale,
						  Color{v, v, v, 255});
		}
	const int textX = x + size * scale + 24;
	DrawText(TextFormat("This is: %s", state.classes[sample.label].c_str()),
			 textX, 190, 20, DARKGREEN);
	DrawText(TextFormat("Network guessed: %s", state.classes[guess].c_str()),
			 textX, 220, 20, guess == sample.label ? DARKGREEN : MAROON);

	int y = 270;
	DrawText("Accuracy on photos it never trains on, after each epoch:", textX,
			 y, 18, DARKGRAY);
	for (std::size_t e = 0; e < state.epochAccuracy.size(); ++e)
		DrawText(TextFormat("  epoch %zu: %.1f%%", e + 1,
							state.epochAccuracy[e] * 100.0f),
				 textX, y += 24, 18, DARKBLUE);

	cancel.setPosition(raylib::Vector2(GetScreenWidth() / 2.0f - 60,
									   GetScreenHeight() - 60.0f));
	cancel.update(GetMousePosition(), focus);
	cancel.draw();
	EndDrawing();
}

// Blocks with its own progress screen; false if cancelled.
bool trainEpochs(int epochs) {
	const auto				&train = state.data.train();
	std::vector<std::size_t> order(train.size());
	std::iota(order.begin(), order.end(), 0);
	bool   cancelled = false;
	Focus  focus;
	Button cancel(
		"Cancel", [&cancelled] { cancelled = true; }, raylib::Vector2(120, 32));
	Progress	 p;
	std::mt19937 rng(std::random_device{}());
	p.epochs = epochs;
	p.images = train.size();
	p.total = train.size() * epochs;
	p.started = GetTime();
	double lastDraw = 0.0;
	for (p.epoch = 1; p.epoch <= epochs; ++p.epoch) {
		std::shuffle(order.begin(), order.end(), rng);
		p.right = 0;
		for (p.image = 0; p.image < train.size();) {
			const auto				&sample = train[order[p.image]];
			const std::vector<float> input = prepare(sample.pixels);
			const std::size_t guess = argmax(state.cnn.feedForward(input));
			p.right += guess == sample.label;
			state.cnn.train(input, oneHot(sample.label, state.classes.size()));
			p.image++;
			p.done++;
			if (GetTime() - lastDraw > 0.1 || p.image == train.size()) {
				lastDraw = GetTime();
				drawProgress(p, sample, guess, cancel, focus);
				if (cancelled || WindowShouldClose() ||
					IsKeyPressed(KEY_ESCAPE))
					return false;
			}
		}
		state.epochAccuracy.push_back(validationAccuracy());
	}
	return true;
}

void train(Machine &machine) {
	if (!state.data.isLoaded() || state.data.empty())
		return notify(machine, "Load a dataset first", true);
	if (!networkMatchesData() && !buildNetwork(machine)) return;
	const int  epochs = static_cast<int>(state.settings.epochs);
	const bool finished = trainEpochs(epochs);
	if (state.photoPath.size())
		showPhoto(state.photoPath, state.photoLabel, machine);
	if (!finished) return notify(machine, "Training stopped");
	notify(machine, TextFormat("Trained %d epoch(s): %.1f%% right on %zu "
							   "photos it never trained on",
							   epochs, state.epochAccuracy.back() * 100.0f,
							   state.data.validation().size()));
}

void saveModel(Machine &machine) {
	if (!state.hasNetwork) return notify(machine, "Nothing to save yet", true);
	try {
		ConvNeuralNetwork::serialize(state.cnn, MODEL_FILE);
		nlohmann::json classes = {{"classes", state.classes}};
		std::ofstream(CLASSES_FILE) << classes.dump(2);
		notify(machine,
			   TextFormat("Saved to %s and %s", MODEL_FILE, CLASSES_FILE));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Save failed: %s", error.what()), true);
	}
}

void loadModel(Machine &machine) {
	if (!std::filesystem::exists(MODEL_FILE) ||
		!std::filesystem::exists(CLASSES_FILE))
		return notify(machine, "No saved model yet: train one and Save", true);
	try {
		ConvNeuralNetwork cnn = ConvNeuralNetwork::deserialize(MODEL_FILE);
		nlohmann::json	  json;
		std::ifstream(CLASSES_FILE) >> json;
		state.cnn = std::move(cnn);
		state.design = CNNDesign::of(state.cnn);
		state.classes = json.at("classes").get<std::vector<std::string>>();
		state.hasNetwork = true;
		state.epochAccuracy.clear();
		measureSpeed();
		// Photos must be prepared at the size the network was trained on.
		for (std::size_t i = 0; i < INPUT_SIZES.size(); ++i)
			if (INPUT_SIZES[i] == state.cnn.getInputWidth())
				state.settings.inputIndex = i;
		if (state.data.inputSize() != state.cnn.getInputWidth()) startLoading();
		if (state.photoPath.size())
			showPhoto(state.photoPath, state.photoLabel, machine);
		if (networkMatchesData())
			state.epochAccuracy.push_back(validationAccuracy());
		notify(machine,
			   TextFormat("Loaded: %zu classes, %zux%zu input",
						  state.classes.size(), state.cnn.getInputWidth(),
						  state.cnn.getInputWidth()));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Load failed: %s", error.what()), true);
	}
}

std::vector<std::string> inputNames() {
	std::vector<std::string> names;
	for (std::size_t size : INPUT_SIZES)
		names.push_back(TextFormat("%zu x %zu", size, size));
	return names;
}

std::string datasetText() {
	const ImageDataset &data = state.data;
	if (!state.scanned)
		return data.error().empty()
				   ? std::string("No dataset loaded")
				   : data.error() + ". Run python_db/animals.py or add "
									"your own class folders.";
	if (!data.isLoaded())
		return TextFormat("Loading photos... %.0f%%", data.progress() * 100);
	std::string text = TextFormat(
		"%zu classes, %zu photos (%zu to train, "
		"%zu to test):",
		data.classes().size(), data.train().size() + data.validation().size(),
		data.train().size(), data.validation().size());
	for (std::size_t i = 0; i < data.classes().size() && i < 6; ++i)
		text += " " + data.classes()[i];
	if (data.classes().size() > 6) text += " ...";
	if (data.skipped())
		text += TextFormat(" (%zu unreadable files skipped)", data.skipped());
	return text;
}

std::string networkText() {
	if (!state.hasNetwork)
		return "No network yet: it is built when photos load";
	const ConvNeuralNetwork &cnn = state.cnn;
	const NeuralNetwork		&fc = cnn.getClassifier();
	return TextFormat(
		"Network: %zux%zu input, %zu conv x %zu filters of %zux%zu (%s), %zu "
		"x %zu neurons (%s), %s output, %zu classes",
		cnn.getInputWidth(), cnn.getInputWidth(), cnn.getNumConvLayers(),
		cnn.getNumFilters(), cnn.getKernelSize(), cnn.getKernelSize(),
		cnn.getConvActivationName().c_str(), fc.getHiddenLayerLength(),
		fc.getNumberOfHiddenNodes(), fc.getHiddenActivationName().c_str(),
		fc.isSoftmax() ? "Softmax" : fc.getOutputActivationName().c_str(),
		state.classes.size());
}

std::string estimateText() {
	if (!state.hasNetwork || state.data.empty()) return "";
	const double seconds =
		state.msPerImage / 1000.0 * state.data.train().size();
	return TextFormat("About %.0f s per epoch", seconds);
}

std::string accuracyText() {
	if (state.epochAccuracy.empty()) return "Not trained yet";
	return TextFormat("Right on unseen photos: %.1f%% (chance: %.0f%%)",
					  state.epochAccuracy.back() * 100.0f,
					  100.0f / std::max<std::size_t>(1, state.classes.size()));
}

FlexBox &helpPanel() {
	static FlexBox panel("How to use", raylib::Vector2());
	static bool	   built = false;
	if (!built) {
		fillHelpPanel(
			panel,
			{"Train a CNN on your own photos: one folder per class in "
			 "traindata_free/ (e.g. traindata_free/cat, traindata_free/dog). "
			 "python_db/animals.py downloads cats and dogs.",
			 "Photos up to 720p are shown as they are, but the network sees "
			 "a small grayscale square of each (shown next to the photo).",
			 "Press Train. 10% of the photos are kept aside: the accuracy on "
			 "them shows how well it works on photos it has never seen.",
			 "Cats vs dogs in grayscale is hard for a small network: anything "
			 "clearly above 50% means it learned something. If training "
			 "accuracy keeps rising while the unseen one drops, it is "
			 "memorising: use more photos or fewer epochs.",
			 "Drop any image file on the window to ask the network about it.",
			 "Design network (N) changes every part of the CNN: conv layers, "
			 "filters, kernel size, the classifier, the activation functions "
			 "and both learning rates."});
		built = true;
	}
	return panel;
}

std::size_t outputCount() {
	return state.data.isLoaded()
			   ? state.data.classes().size()
			   : std::max<std::size_t>(2, state.classes.size());
}

std::string designSummary() {
	const CNNDesign &d = state.design;
	std::string		 text = d.describe(inputSize(), outputCount());
	if (d.pooledSide(inputSize()) == 0) return text;
	const bool inUse = state.hasNetwork &&
					   state.cnn.getInputWidth() == inputSize() &&
					   d.sameShape(CNNDesign::of(state.cnn));
	return text + (inUse ? " This is the network in use."
						 : " Press Build to use this design.");
}

void buildDesign(Machine &machine) {
	if (!state.data.isLoaded() || state.data.empty())
		return notify(machine, "Load photos first", true);
	if (!buildNetwork(machine)) return;
	if (state.photoPath.size())
		showPhoto(state.photoPath, state.photoLabel, machine);
}

FlexBox &designPanel(Machine &machine) {
	static FlexBox panel("Network design", raylib::Vector2(),
						 FlexBox::Direction::Column, 8.0f, 6.0f);
	static bool	   built = false;
	if (built) return panel;
	fillDesignPanel(panel, state.design,
					{[] { return designSummary(); },
					 [&machine] { buildDesign(machine); },
					 [] {
						 if (state.hasNetwork)
							 state.design.applyRates(state.cnn);
					 }});
	built = true;
	return panel;
}

void openDesign(Machine &machine) {
	if (state.hasNetwork) state.design = CNNDesign::of(state.cnn);
	designPanel(machine).setVisible(true);
}

FlexBox &dataPanel(Machine &machine) {
	constexpr float width = 250.0f;
	static FlexBox	panel("Data & network", raylib::Vector2(),
						  FlexBox::Direction::Column, 8.0f, 6.0f);
	static bool		built = false;
	if (built) return panel;
	panel.add<Label>([] { return datasetText(); }, width, 3);
	panel.add<Slider>(
		"Photos per class", 10.0f, 2000.0f, 10.0f,
		[] { return state.settings.perClass; },
		[](float value) { state.settings.perClass = value; },
		raylib::Vector2(width, 36));
	panel.add<Button>(
		"Reload photos",
		[&machine] {
			startLoading();
			if (!state.scanned) notify(machine, state.data.error(), true);
		},
		raylib::Vector2(width, 26));
	panel.add<Dropdown>(
		"Network input (what it sees)", inputNames(),
		[] { return state.settings.inputIndex; },
		[&machine](std::size_t index) {
			if (index == state.settings.inputIndex) return;
			state.settings.inputIndex = index;
			state.hasNetwork = false; // rebuilt for the new size
			startLoading();
			notify(machine, "Reloading photos at the new size");
		},
		raylib::Vector2(width, 44));
	panel.add<Button>(
		"Design network (N)", [&machine] { openDesign(machine); },
		raylib::Vector2(width, 26));
	panel.add<Label>([] { return networkText(); }, width, 4);
	panel.layout();
	built = true;
	return panel;
}

FlexBox &trainPanel(Machine &machine) {
	constexpr float			  width = 250.0f;
	constexpr raylib::Vector2 half((width - 6.0f) / 2.0f, 26.0f);
	static FlexBox			  panel("Train & test", raylib::Vector2(),
									FlexBox::Direction::Column, 8.0f, 6.0f);
	static bool				  built = false;
	if (built) return panel;
	panel.add<Slider>(
		"Epochs", 1.0f, 50.0f, 1.0f, [] { return state.settings.epochs; },
		[](float value) { state.settings.epochs = value; },
		raylib::Vector2(width, 36));
	panel.add<Label>([] { return estimateText(); }, width);
	panel.add<Button>(
		"Train (T)", [&machine] { train(machine); },
		raylib::Vector2(width, 30));
	panel.add<Label>([] { return accuracyText(); }, width, 2);
	panel.add<Button>(
		"Test another photo", [&machine] { showRandomTestPhoto(machine); },
		raylib::Vector2(width, 26));
	panel.add<Label>("Or drop any image file on the window.", width);
	FlexBox &files = panel.add<FlexBox>("", raylib::Vector2(),
										FlexBox::Direction::Row, 0.0f, 6.0f);
	files.add<Button>("Save", [&machine] { saveModel(machine); }, half);
	files.add<Button>("Load", [&machine] { loadModel(machine); }, half);
	files.layout();
	panel.add<Button>(
		"Help", [] { helpPanel().setVisible(true); },
		raylib::Vector2(width, 26));
	panel.layout();
	built = true;
	return panel;
}

Rectangle fit(const Texture2D &texture, Rectangle area) {
	const float scale =
		std::min(area.width / texture.width, area.height / texture.height);
	const float w = texture.width * scale;
	const float h = texture.height * scale;
	return {area.x + (area.width - w) / 2, area.y + (area.height - h) / 2, w,
			h};
}

void drawTexture(const Texture2D &texture, Rectangle area) {
	const Rectangle destination = fit(texture, area);
	DrawTexturePro(texture,
				   {0, 0, static_cast<float>(texture.width),
					static_cast<float>(texture.height)},
				   destination, {0, 0}, 0, WHITE);
	DrawRectangleLinesEx(destination, 1, DARKGRAY);
}

void drawPredictions(Rectangle area) {
	if (state.predictions.empty()) {
		DrawText("Train the network (or Load one) to see its guess.", area.x,
				 area.y, 16, GRAY);
		return;
	}
	std::vector<std::size_t> order(state.predictions.size());
	std::iota(order.begin(), order.end(), 0);
	std::sort(order.begin(), order.end(), [](std::size_t a, std::size_t b) {
		return state.predictions[a] > state.predictions[b];
	});
	order.resize(std::min<std::size_t>(order.size(), 5));
	const std::size_t best = order.front();
	const bool		  right = best == state.photoLabel;
	DrawText(TextFormat("Guess: %s (%.0f%%)", state.classes[best].c_str(),
						state.predictions[best] * 100.0f),
			 area.x, area.y, 20,
			 state.photoLabel == NONE ? DARKBLUE
									  : (right ? DARKGREEN : MAROON));
	float y = area.y + 30;
	for (std::size_t index : order) {
		const float value = std::clamp(state.predictions[index], 0.0f, 1.0f);
		const float barX = area.x + 110;
		const float barW = std::max(40.0f, area.width - 170);
		DrawText(state.classes[index].substr(0, 12).c_str(), area.x, y + 3, 14,
				 BLACK);
		DrawRectangle(barX, y, barW, 18, LIGHTGRAY);
		DrawRectangle(barX, y, barW * value, 18,
					  index == state.photoLabel ? GREEN
					  : index == best			? ORANGE
												: BLUE);
		DrawText(TextFormat("%.1f%%", value * 100), barX + barW + 6, y + 3, 14,
				 BLACK);
		y += 24;
	}
	DrawText(area.width < 360 ? "Green: right   Orange: guess"
							  : "Green: the right answer    Orange: the "
								"network's guess",
			 area.x, y + 4, 14, GRAY);
}

void drawLoading(Rectangle area) {
	DrawText(datasetText().c_str(), area.x, area.y, 18, DARKGRAY);
	const Rectangle bar = {area.x, area.y + 30, area.width, 18};
	DrawRectangleRec(bar, LIGHTGRAY);
	DrawRectangleRec({bar.x, bar.y, bar.width * state.data.progress(), 18},
					 DARKBLUE);
}

void drawNoData(Rectangle area) {
	const char *lines[] = {
		"No photos to train on yet.",
		"Get cats and dogs (about 800 MB download, 35 MB kept):",
		"    cd python_db && python3 animals.py",
		"or make your own: one folder per class inside traindata_free/,",
		"e.g. traindata_free/apple/*.jpg and traindata_free/banana/*.jpg.",
		"Then press 'Reload photos'."};
	float y = area.y;
	for (const char *line : lines) {
		DrawText(line, area.x, y, 18, y == area.y ? BLACK : DARKGRAY);
		y += 28;
	}
}

void drawPhotoArea(Rectangle area) {
	if (!state.scanned) return drawNoData(area);
	if (!state.data.isLoaded()) return drawLoading(area);
	if (!state.photo.id) {
		DrawText("Press 'Test another photo'.", area.x, area.y, 18, DARKGRAY);
		return;
	}
	const char *caption =
		state.photoLabel == NONE
			? TextFormat("Your image (%dx%d)", state.photo.width,
						 state.photo.height)
			: TextFormat("Test photo of a %s (%dx%d), never used in training",
						 state.classes.empty() ||
								 state.photoLabel >= state.classes.size()
							 ? "?"
							 : state.classes[state.photoLabel].c_str(),
						 state.photo.width, state.photo.height);
	DrawText(caption, area.x, area.y, 16, DARKGRAY);
	const float photoHeight = area.height * 0.62f;
	drawTexture(state.photo, {area.x, area.y + 24, area.width, photoHeight});

	const float bottom = area.y + 24 + photoHeight + 12;
	const float height = area.y + area.height - bottom;
	if (area.width < 420) // small window: bars only, full width
		return drawPredictions({area.x, bottom, area.width, height});
	const float seenSize = std::min(128.0f, height - 20);
	const char *seenLabel = "Network's view";
	DrawText(seenLabel, area.x, bottom, 14, DARKGRAY);
	if (seenSize > 16)
		drawTexture(state.seen, {area.x, bottom + 18, seenSize, seenSize});
	const float barsX =
		std::max(seenSize, static_cast<float>(MeasureText(seenLabel, 14))) + 24;
	drawPredictions({area.x + barsX, bottom, area.width - barsX, height});
}

void handleDroppedFile(Machine &machine) {
	if (!IsFileDropped()) return;
	FilePathList files = LoadDroppedFiles();
	if (files.count > 0) {
		const std::string path = files.paths[0];
		if (ImageDataset::isImageFile(path))
			showPhoto(path, NONE, machine);
		else
			notify(machine, "Drop a .png, .jpg or .bmp image", true);
	}
	UnloadDroppedFiles(files);
}

} // namespace

int handleFreeTrainingState(Machine &machine) {
	if (!isTyping(machine) && IsKeyPressed(KEY_ESCAPE))
		return STATE::MENU::MAIN;
	static bool firstVisit = true;
	if (firstVisit) {
		startLoading();
		firstVisit = false;
	}
	if (state.scanned && !state.data.isLoaded()) {
		if (state.data.poll()) {
			if (state.data.empty())
				notify(machine, "No readable photos found", true);
			else {
				if (!networkMatchesData()) buildNetwork(machine);
				showRandomTestPhoto(machine);
			}
		}
	}

	FlexBox			  &data = dataPanel(machine);
	FlexBox			  &trainBox = trainPanel(machine);
	FlexBox			  &help = helpPanel();
	FlexBox			  &designer = designPanel(machine);
	static PanelAnchor designAnchor;
	static PanelAnchor dataAnchor;
	static PanelAnchor trainAnchor;
	static PanelAnchor helpAnchor;
	dataAnchor.apply(
		data, [](raylib::Vector2) { return raylib::Vector2(10.0f, 52.0f); });
	trainAnchor.apply(trainBox, [](raylib::Vector2 size) {
		return raylib::Vector2(GetScreenWidth() - size.x - 10.0f, 52.0f);
	});
	helpAnchor.apply(help, [](raylib::Vector2 size) {
		return raylib::Vector2((GetScreenWidth() - size.x) / 2.0f, 80.0f);
	});
	designAnchor.apply(designer, [](raylib::Vector2 size) {
		return raylib::Vector2((GetScreenWidth() - size.x) / 2.0f,
							   (GetScreenHeight() - size.y) / 2.0f);
	});
	Button				 &back = backButton(machine);
	const raylib::Vector2 mouse = GetMousePosition();
	back.update(mouse, machine.focus);
	designer.update(mouse, machine.focus);
	help.update(mouse, machine.focus);
	data.update(mouse, machine.focus);
	trainBox.update(mouse, machine.focus);
	handleDroppedFile(machine);
	if (!isTyping(machine) && IsKeyPressed(KEY_T)) train(machine);
	if (!isTyping(machine) && IsKeyPressed(KEY_N)) openDesign(machine);

	BeginDrawing();
	ClearBackground(RAYWHITE);
	const char *title = "Free Training";
	DrawText(title, (GetScreenWidth() - MeasureText(title, 28)) / 2, 14, 28,
			 BLACK);
	const float left = 10.0f + data.getSize().x + 20.0f;
	const float right = GetScreenWidth() - trainBox.getSize().x - 30.0f;
	drawPhotoArea(
		{left, 56, std::max(100.0f, right - left), GetScreenHeight() - 70.0f});
	data.draw();
	trainBox.draw();
	help.draw();
	designer.draw();
	back.draw();
	data.drawOverlay();
	designer.drawOverlay();
	drawNotice(machine);
	DrawFPS(drawFpsPos.x, drawFpsPos.y);
	EndDrawing();
	return machine.state;
}
