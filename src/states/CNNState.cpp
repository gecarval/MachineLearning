#include "FlexBox.hpp"
#include "Machine.hpp"
#include "Slider.hpp"

// Canvas configuration
namespace CanvasConfig {
constexpr int GRID_SIZE = 28;
// Brush radius in grid cells with Gaussian falloff.
// Matches closely with MNIST Database
constexpr int BRUSH_RADIUS = 1;
// Gaussian sigma for brush softness — mimics ink diffusion in MNIST samples.
constexpr float BRUSH_SIGMA = 0.60f;

// Dynamic sizing based on screen
inline float getCellSize() {
	const float minDimension = std::min(GetScreenWidth(), GetScreenHeight());
	return (std::max(10.0f, minDimension / 40.0f));
}

inline float getCanvasSize() {
	return (GRID_SIZE * getCellSize());
}
} // namespace CanvasConfig

struct Canvas {
	std::vector<std::vector<float>> grid;
	Vector2							position;

	Canvas()
		: grid(CanvasConfig::GRID_SIZE,
			   std::vector<float>(CanvasConfig::GRID_SIZE, 0.0f)),
		  position{0, 0} {
	}

	bool importImageCanvas(const std::string &filename) {
		Image canvasImage{};
		canvasImage = LoadImage(filename.c_str());
		if (canvasImage.data) {
			TraceLog(LOG_INFO, "Canvas imported successfully from %s",
					 filename.c_str());
		} else {
			TraceLog(LOG_ERROR, "Failed to import canvas image!");
			return (true);
		}
		for (int y = 0; y < canvasImage.height; y++) {
			for (int x = 0; x < canvasImage.width; x++) {
				const Color colorVal = GetImageColor(canvasImage, x, y);
				const float value = static_cast<float>(colorVal.r) / 255.0f;
				this->grid[y][x] = value;
			}
		}
		UnloadImage(canvasImage);
		return (false);
	}

	void exportImageCanvas(const std::string &filename) const {
		const int width = CanvasConfig::GRID_SIZE;
		const int height = CanvasConfig::GRID_SIZE;
		Image	  canvasImage = GenImageColor(width, height, BLACK);
		for (int y = 0; y < height; y++) {
			for (int x = 0; x < width; x++) {
				const float			val = this->grid[y][x];
				const unsigned char colorVal =
					static_cast<unsigned char>(val * 255.0f);
				const Color pixelColor =
					(Color){colorVal, colorVal, colorVal, 255};
				ImageDrawPixel(&canvasImage, x, y, pixelColor);
			}
		}
		if (ExportImage(canvasImage, filename.c_str())) {
			TraceLog(LOG_INFO, "Canvas exported successfully to %s",
					 filename.c_str());
		} else {
			TraceLog(LOG_ERROR, "Failed to export canvas image!");
		}
		UnloadImage(canvasImage);
	}

	void putConvolutionResultOnCanvas(Machine			&machine,
									  std::vector<float> input,
									  const size_t filter, const size_t layer) {
		// Build a column DMatrix from the flat input vector as
		// getConvOnAFilterFunnel expects.
		DMatrix inputMatrix(input.size(), 1);
		for (size_t i = 0; i < input.size(); ++i) {
			inputMatrix(i, 0) = input[i];
		}
		DMatrix featureMap =
			machine.CNN.getConvOnAFilterFunnel(inputMatrix, filter, layer);
		featureMap = featureMap.transpose();
		for (size_t r = 0; r < featureMap.getRowLength(); r++) {
			for (size_t c = 0; c < featureMap.getColLength(); c++) {
				this->setPixel(static_cast<int>(r), static_cast<int>(c),
							   featureMap(r, c));
			}
		}
	}

	void clear() {
		for (auto &row : this->grid) {
			std::fill(row.begin(), row.end(), 0.0f);
		}
	}

	// Gaussian brush: accumulates ink with a smooth falloff so stroke edges
	// produced by anti-aliased pen tablets
	void paintPixelGaussian(int cx, int cy, float value) {
		const int	R = CanvasConfig::BRUSH_RADIUS;
		const float sigma = CanvasConfig::BRUSH_SIGMA;
		const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
		for (int dy = -R; dy <= R; ++dy) {
			for (int dx = -R; dx <= R; ++dx) {
				const float dist2 = static_cast<float>(dx * dx + dy * dy);
				const float weight = std::exp(-dist2 * inv2s2);
				const int	px = cx + dx;
				const int	py = cy + dy;
				if (px >= 0 && px < CanvasConfig::GRID_SIZE && py >= 0 &&
					py < CanvasConfig::GRID_SIZE) {
					// Additive blend, clamped to [0,1] — lets strokes overlap
					// and build up, the same way real ink does.
					float &cell = this->grid[py][px];
					cell = std::min(1.0f, cell + value * weight);
				}
			}
		}
	}

	// Re-centres the drawn digit inside the 28×28 grid using centre-of-mass,
	// matching the MNIST normalisation pipeline (Lecun et al., 1998).
	// Leaves a 2-pixel margin on all sides, consistent with MNIST padding.
	void centreDigit() {
		constexpr int G = CanvasConfig::GRID_SIZE;

		// 1. Compute bounding box of non-zero pixels.
		int minR = G, maxR = -1, minC = G, maxC = -1;
		for (int r = 0; r < G; ++r) {
			for (int c = 0; c < G; ++c) {
				if (this->grid[r][c] > 0.01f) {
					if (r < minR) minR = r;
					if (r > maxR) maxR = r;
					if (c < minC) minC = c;
					if (c > maxC) maxC = c;
				}
			}
		}
		// canvas is empty
		if (maxR < 0) {
			return;
		}

		// 2. Compute centre of mass (weighted by pixel value).
		float sumW = 0.0f, sumR = 0.0f, sumC = 0.0f;
		for (int r = minR; r <= maxR; ++r) {
			for (int c = minC; c <= maxC; ++c) {
				const float w = this->grid[r][c];
				sumW += w;
				sumR += w * static_cast<float>(r);
				sumC += w * static_cast<float>(c);
			}
		}
		const float comR = (sumW > 0.0f) ? sumR / sumW : (minR + maxR) / 2.0f;
		const float comC = (sumW > 0.0f) ? sumC / sumW : (minC + maxC) / 2.0f;

		// 3. Compute integer shift to move centre of mass to the canvas centre.
		const float targetR = (G - 1) / 2.0f;
		const float targetC = (G - 1) / 2.0f;
		const int	shiftR = static_cast<int>(std::round(targetR - comR));
		const int	shiftC = static_cast<int>(std::round(targetC - comC));

		if (shiftR == 0 && shiftC == 0) {
			return;
		}

		// 4. Copy with the shift applied (unvisited cells stay 0).
		std::vector<std::vector<float>> shifted(G, std::vector<float>(G, 0.0f));
		for (int r = 0; r < G; ++r) {
			for (int c = 0; c < G; ++c) {
				const int nr = r + shiftR;
				const int nc = c + shiftC;
				if (nr >= 0 && nr < G && nc >= 0 && nc < G)
					shifted[nr][nc] = this->grid[r][c];
			}
		}
		this->grid = std::move(shifted);
	}

	// Hard-set a single pixel — used for erasing and image import.
	void setPixel(int x, int y, float value) {
		if (x >= 0 && x < CanvasConfig::GRID_SIZE && y >= 0 &&
			y < CanvasConfig::GRID_SIZE) {
			this->grid[y][x] = Clamp(value, 0.0f, 1.0f);
		}
	}

	float getPixel(int x, int y) const {
		if (x >= 0 && x < CanvasConfig::GRID_SIZE && y >= 0 &&
			y < CanvasConfig::GRID_SIZE) {
			return (this->grid[y][x]);
		}
		return (0);
	}

	std::vector<float> toVector() const {
		std::vector<float> result;
		result.reserve(CanvasConfig::GRID_SIZE * CanvasConfig::GRID_SIZE);
		for (const auto &row : this->grid) {
			result.insert(result.end(), row.begin(), row.end());
		}
		return (result);
	}
};

// UI state
struct CNNState {
	Canvas			   canvas;
	int				   currentLabel = 0;
	bool			   isPredicting = false;
	std::vector<float> predictions;

	CNNState() : predictions(10, 0.0f) {
	}
};

static CNNState cnnState;

// Layout calculation
struct Layout {
	Vector2 canvasPos;
	Vector2 predictionPos;
	Vector2 instructionPos;
	float	titleY;
	float	cellSize;
	float	canvasSize;
	bool	showPredictionsSide;

	static Layout calculate() {
		Layout layout;

		const int screenW = GetScreenWidth();
		const int screenH = GetScreenHeight();

		layout.cellSize = CanvasConfig::getCellSize();
		layout.canvasSize = CanvasConfig::getCanvasSize();
		layout.titleY = 20.0f;

		// Determine if we have space for side-by-side layout
		constexpr float PREDICTION_WIDTH = 300.0f;
		constexpr float MIN_PADDING = 20.0f;
		layout.showPredictionsSide =
			(screenW >= layout.canvasSize + PREDICTION_WIDTH + MIN_PADDING * 3);

		// Calculate canvas position (centered or left-aligned)
		if (layout.showPredictionsSide) {
			// Side-by-side layout
			const float totalWidth =
				layout.canvasSize + PREDICTION_WIDTH + MIN_PADDING;
			layout.canvasPos.x = (screenW - totalWidth) / 2.0f;
			layout.predictionPos.x =
				layout.canvasPos.x + layout.canvasSize + MIN_PADDING;
		} else {
			// Stacked layout
			layout.canvasPos.x = (screenW - layout.canvasSize) / 2.0f;
			layout.predictionPos.x = MIN_PADDING;
		}

		// Vertical positioning
		const float titleHeight = 60.0f;
		const float instructionHeight = 120.0f;
		const float availableHeight = screenH - titleHeight - instructionHeight;

		if (layout.showPredictionsSide) {
			// Center canvas vertically
			layout.canvasPos.y =
				titleHeight + (availableHeight - layout.canvasSize) / 2.0f;
			layout.predictionPos.y = layout.canvasPos.y;
		} else {
			// Stack vertically with predictions below
			layout.canvasPos.y = titleHeight + 20.0f;
			layout.predictionPos.y =
				layout.canvasPos.y + layout.canvasSize + 20.0f;
		}

		// Instructions at bottom
		layout.instructionPos.x = 20.0f;
		layout.instructionPos.y = screenH - instructionHeight + 10.0f;

		return (layout);
	}
};

// Helper functions
static void drawCanvas(const Canvas &canvas, float cellSize) {
	const Vector2 &pos = canvas.position;
	const float	   canvasSize = cellSize * CanvasConfig::GRID_SIZE;

	// Draw grid
	for (int y = 0; y < CanvasConfig::GRID_SIZE; ++y) {
		for (int x = 0; x < CanvasConfig::GRID_SIZE; ++x) {
			const float			value = canvas.getPixel(x, y);
			const unsigned char brightness =
				static_cast<unsigned char>(value * 255);
			const Color cellColor = {brightness, brightness, brightness, 255};

			const Rectangle cell = {pos.x + x * cellSize, pos.y + y * cellSize,
									cellSize, cellSize};

			DrawRectangleRec(cell, cellColor);

			// Only draw grid lines if cells are large enough
			if (cellSize >= 15.0f) {
				DrawRectangleLinesEx(cell, 1.0f, LIGHTGRAY);
			}
		}
	}

	// Draw border
	DrawRectangleLinesEx({pos.x, pos.y, canvasSize, canvasSize}, 2.0f, BLACK);
}

static void drawPredictions(const std::vector<float> &predictions,
							Vector2 position, bool compact) {
	const float BAR_WIDTH = compact ? 150.0f : 200.0f;
	const float BAR_HEIGHT = compact ? 25.0f : 30.0f;
	const float SPACING = compact ? 3.0f : 5.0f;
	const int	titleSize = compact ? 18 : 20;
	const int	labelSize = compact ? 16 : 18;
	const int	percentSize = compact ? 14 : 16;

	// Find max prediction for highlighting
	int	  maxIdx = 0;
	float maxVal = predictions[0];
	for (int i = 1; i < 10; ++i) {
		if (predictions[i] > maxVal) {
			maxVal = predictions[i];
			maxIdx = i;
		}
	}

	// Headline: the answer first, the full distribution below it.
	DrawText(TextFormat("Prediction: %d  (%.1f%%)", maxIdx, maxVal * 100.0f),
			 position.x, position.y - 30, titleSize, DARKBLUE);

	for (int i = 0; i < 10; ++i) {
		const float yPos = position.y + i * (BAR_HEIGHT + SPACING);

		// Draw label
		DrawText(TextFormat("%d:", i), position.x, yPos + 6, labelSize, BLACK);

		// Draw background bar
		const Rectangle bgBar = {position.x + 25, yPos, BAR_WIDTH, BAR_HEIGHT};
		DrawRectangleRec(bgBar, LIGHTGRAY);

		// Draw prediction bar
		const float		confidence = Clamp(predictions[i], 0.0f, 1.0f);
		const Rectangle predBar = {position.x + 25, yPos,
								   BAR_WIDTH * confidence, BAR_HEIGHT};

		// Color based on if it's the current label or highest prediction
		Color barColor = BLUE;
		if (i == cnnState.currentLabel) {
			barColor = GREEN;
		} else if (i == maxIdx && cnnState.isPredicting) {
			barColor = ORANGE;
		}
		DrawRectangleRec(predBar, barColor);

		// Draw border
		DrawRectangleLinesEx(bgBar, 1.0f, BLACK);

		// Draw percentage
		const float percentX = position.x + 30 + BAR_WIDTH;
		DrawText(TextFormat("%.1f%%", confidence * 100), percentX, yPos + 6,
				 percentSize, BLACK);
	}
}

static void handleCanvasInput(Canvas &canvas, float cellSize) {
	if (!IsWindowFocused()) {
		return;
	}

	const Vector2	mousePos = GetMousePosition();
	const float		canvasSize = cellSize * CanvasConfig::GRID_SIZE;
	const Rectangle canvasBounds = {canvas.position.x, canvas.position.y,
									canvasSize, canvasSize};

	if (CheckCollisionPointRec(mousePos, canvasBounds)) {
		const int gridX =
			static_cast<int>((mousePos.x - canvas.position.x) / cellSize);
		const int gridY =
			static_cast<int>((mousePos.y - canvas.position.y) / cellSize);

		// Draw with Gaussian brush — produces soft, anti-aliased strokes
		// that match the ink-diffusion characteristics of MNIST samples.
		if (IsMouseButtonDown(MOUSE_LEFT_BUTTON)) {
			canvas.paintPixelGaussian(gridX, gridY, 1.0f);
		}

		// Erase with a hard square brush (right mouse button).
		if (IsMouseButtonDown(MOUSE_RIGHT_BUTTON)) {
			const int R = CanvasConfig::BRUSH_RADIUS;
			for (int dy = -R; dy <= R; ++dy) {
				for (int dx = -R; dx <= R; ++dx) {
					canvas.setPixel(gridX + dx, gridY + dy, 0.0f);
				}
			}
		}
	}
}

void loadTrainingData(
	std::vector<std::pair<std::vector<float>, std::vector<float>>> &data) {
	const std::string directory = "traindata/";
	for (int number = 0; number < 10; number++) {
		for (int fileNumber = 0; fileNumber < 10000; fileNumber++) {
			const std::string subdirectory = std::to_string(number);
			const std::string num = std::to_string(fileNumber);
			const std::string pad = std::string(5 - num.length(), '0');
			const std::string image = "/image_" + pad + num;
			const std::string filename = directory + subdirectory + image;
			const std::string extension = ".png";
			if (!std::filesystem::exists(filename + extension)) {
				continue;
			}
			Canvas tempCanvas;
			if (!tempCanvas.importImageCanvas(filename + extension)) {
				std::vector<float> input = tempCanvas.toVector();
				std::vector<float> target(10, 0.0f);
				target[number] = 1.0f;
				data.push_back(std::make_pair(input, target));
			}
		}
	}
}

// Prediction history recorded while training. Before each sample is
// learned, the network predicts it; every `bucketSize` samples we store the
// share of correct guesses and the mean confidence on the right digit.
struct TrainHistory {
	std::vector<float> accuracy;   // 0..1 per bucket
	std::vector<float> confidence; // 0..1 per bucket
	long			   bucketSize = 1;
	long			   bucketsPerEpoch = 1;
	long			   totalBuckets = 1;
};

static void drawPredictionGraph(const TrainHistory &h, Rectangle r) {
	DrawRectangleRec(r, WHITE);
	// Horizontal grid: 0%, 25%, 50%, 75%, 100%
	for (int g = 0; g <= 4; ++g) {
		const float y = r.y + r.height * (1.0f - g / 4.0f);
		DrawLine(static_cast<int>(r.x), static_cast<int>(y),
				 static_cast<int>(r.x + r.width), static_cast<int>(y),
				 LIGHTGRAY);
		DrawText(TextFormat("%d%%", g * 25), static_cast<int>(r.x) - 40,
				 static_cast<int>(y) - 5, 10, DARKGRAY);
	}
	const float stepX =
		r.width / static_cast<float>(std::max<long>(1, h.totalBuckets - 1));
	// Vertical markers at epoch boundaries
	const long epochs = h.totalBuckets / std::max<long>(1, h.bucketsPerEpoch);
	for (long e = 1; e < epochs; ++e) {
		const float x = r.x + stepX * static_cast<float>(e * h.bucketsPerEpoch);
		DrawLine(static_cast<int>(x), static_cast<int>(r.y),
				 static_cast<int>(x), static_cast<int>(r.y + r.height),
				 Fade(GRAY, 0.5f));
		if (epochs <= 20)
			DrawText(TextFormat("E%ld", e + 1), static_cast<int>(x) + 3,
					 static_cast<int>(r.y) + 3, 10, GRAY);
	}
	auto plot = [&](const std::vector<float> &v, Color c) {
		for (size_t i = 1; i < v.size(); ++i) {
			const Vector2 a = {r.x + stepX * (i - 1),
							   r.y + r.height * (1.0f - v[i - 1])};
			const Vector2 b = {r.x + stepX * i, r.y + r.height * (1.0f - v[i])};
			DrawLineEx(a, b, 2.0f, c);
		}
		if (v.size() == 1)
			DrawCircleV({r.x, r.y + r.height * (1.0f - v[0])}, 2.0f, c);
	};
	plot(h.confidence, ORANGE);
	plot(h.accuracy, BLUE);
	DrawRectangleLinesEx(r, 1.0f, BLACK);

	// Legend under the graph
	const int ly = static_cast<int>(r.y + r.height) + 8;
	DrawRectangle(static_cast<int>(r.x), ly + 3, 12, 4, BLUE);
	DrawText("correct predictions", static_cast<int>(r.x) + 18, ly, 10,
			 DARKGRAY);
	DrawRectangle(static_cast<int>(r.x) + 150, ly + 3, 12, 4, ORANGE);
	DrawText("confidence on the right digit", static_cast<int>(r.x) + 168, ly,
			 10, DARKGRAY);
}

void DrawLoadingBar(int currentEpoch, int totalEpochs, int currentIndex,
					int totalItems, double averageItemTime,
					const TrainHistory &history) {
	const float progress =
		static_cast<float>(currentIndex) / static_cast<float>(totalItems);
	const int barWidth = 400;
	const int barHeight = 30;
	const int x = (GetScreenWidth() - barWidth) / 2;
	const int y = 60;

	// 1. Items left in the CURRENT epoch
	const int	 itemsLeftInCurrentEpoch = totalItems - currentIndex;
	const double timeLeftThisEpoch = averageItemTime * itemsLeftInCurrentEpoch;

	// 2. Full epochs remaining AFTER the current one
	const int	 fullEpochsRemaining = totalEpochs - currentEpoch - 1;
	const double timeForFutureEpochs =
		averageItemTime * totalItems * fullEpochsRemaining;

	const double timeLeftForAllTraining =
		timeLeftThisEpoch + timeForFutureEpochs;

	// Formatting seconds into MM:SS for better readability
	const int mins = static_cast<int>(timeLeftForAllTraining) / 60;
	const int secs = static_cast<int>(timeLeftForAllTraining) % 60;

	ClearBackground(RAYWHITE);

	DrawText(
		TextFormat("Training... Epoch %d/%d", currentEpoch + 1, totalEpochs), x,
		y - 35, 20, BLACK);

	// Progress bar
	DrawRectangle(x, y, barWidth, barHeight, LIGHTGRAY);
	DrawRectangle(x, y, static_cast<int>(barWidth * progress), barHeight, BLUE);
	DrawRectangleLinesEx(
		{(float)x, (float)y, (float)barWidth, (float)barHeight}, 2.0f, BLACK);

	DrawText(TextFormat("Estimated time left: %02d:%02d", mins, secs), x,
			 y + barHeight + 10, 20, DARKGRAY);
	if (!history.accuracy.empty())
		DrawText(TextFormat("Last %ld images: %.0f%% correct, %.0f%% sure",
							history.bucketSize,
							history.accuracy.back() * 100.0f,
							history.confidence.back() * 100.0f),
				 x, y + barHeight + 35, 20, DARKGRAY);

	const Rectangle graph = {
		60.0f, static_cast<float>(y + barHeight + 75),
		static_cast<float>(GetScreenWidth() - 100),
		static_cast<float>(GetScreenHeight() - (y + barHeight + 75) - 80)};
	if (graph.height > 40.0f) drawPredictionGraph(history, graph);
}

void trainModel(Machine &machine, const int epoch) {
	std::vector<std::pair<std::vector<float>, std::vector<float>>> trainingData;
	loadTrainingData(trainingData);
	if (trainingData.empty()) {
		return;
	}
	// Randomize training data order for better training
	std::shuffle(trainingData.begin(), trainingData.end(),
				 std::default_random_engine(std::random_device{}()));
	// Training blocks the main loop, so the cancel button has its own Focus.
	bool   cancelled = false;
	Focus  trainFocus;
	Button cancelTrainButton(
		"Cancel", [&cancelled]() { cancelled = true; },
		raylib::Vector2(100, 30));
	const long	 itemCount = static_cast<long>(trainingData.size());
	TrainHistory history;
	// ~25 points per epoch, at least one image per point
	history.bucketSize = std::max<long>(1, itemCount / 600);
	history.bucketsPerEpoch =
		(itemCount + history.bucketSize - 1) / history.bucketSize;
	history.totalBuckets = history.bucketsPerEpoch * epoch;
	double averageItemTime = 0.0;
	long   totalItemsProcessed = 0;
	for (int e = 0; e < epoch; ++e) {
		long  bucketCount = 0;
		float bucketCorrect = 0.0f;
		float bucketConfidence = 0.0f;
		for (long i = 0; i < itemCount; ++i) {
			double					  startTime = GetTime();
			const std::vector<float> &target = trainingData[i].second;
			// Predict before learning this sample, to see how the
			// network's guesses evolve over the epochs.
			const std::vector<float> pred =
				machine.CNN.feedForward(trainingData[i].first);
			const auto label = std::distance(
				target.begin(), std::max_element(target.begin(), target.end()));
			const auto guess = std::distance(
				pred.begin(), std::max_element(pred.begin(), pred.end()));
			bucketCorrect += (guess == label) ? 1.0f : 0.0f;
			bucketConfidence += std::clamp(pred[label], 0.0f, 1.0f);
			if (++bucketCount == history.bucketSize || i == itemCount - 1) {
				history.accuracy.push_back(bucketCorrect / bucketCount);
				history.confidence.push_back(bucketConfidence / bucketCount);
				bucketCount = 0;
				bucketCorrect = 0.0f;
				bucketConfidence = 0.0f;
			}
			machine.CNN.train(trainingData[i].first, target);
			// Cumulative Moving Average for smoother time estimation
			double frameTime = GetTime() - startTime;
			totalItemsProcessed++;
			averageItemTime =
				(averageItemTime * (totalItemsProcessed - 1) + frameTime) /
				totalItemsProcessed;
			// draw every X items to improve performance (Optional)
			if (i % 10 == 0 || i == itemCount - 1) {
				BeginDrawing();
				DrawLoadingBar(e, epoch, i, itemCount, averageItemTime,
							   history);

				cancelTrainButton.setPosition(raylib::Vector2(
					GetScreenWidth() / 2.0f - 50, GetScreenHeight() - 45.0f));
				cancelTrainButton.update(GetMousePosition(), trainFocus);
				cancelTrainButton.draw();

				// Training runs its own loop: the window's close button
				// cancels it (and then closes the app).
				if (cancelled || WindowShouldClose()) {
					EndDrawing();
					TraceLog(LOG_INFO, "Training cancelled");
					return;
				}
				EndDrawing();
			}
		}
	}
}

void saveGrid(void) {
	const std::string directory = "traindata/";
	const std::string subdirectory = std::to_string(cnnState.currentLabel);
	try {
		if (!std::filesystem::exists(directory)) {
			std::filesystem::create_directory(directory);
		}
		if (!std::filesystem::exists(directory + subdirectory)) {
			std::filesystem::create_directory(directory + subdirectory);
		}
	} catch (const std::exception &error) {
		std::cerr << "ERROR: " << error.what() << std::endl;
	}
	for (int number = 0; number < 100000; number++) {
		// Pad to 5 digits to match loadTrainingData expectations.
		const std::string num = std::to_string(number);
		const std::string pad = std::string(5 - num.length(), '0');
		const std::string filename =
			directory + subdirectory + "/image_" + pad + num + ".png";
		if (!std::filesystem::exists(filename)) {
			cnnState.canvas.exportImageCanvas(filename);
			break;
		}
	}
}

void convuluctionGallery(Machine &machine, std::vector<float> input) {
	const int numFilters = machine.CNN.getNumFilters();
	const int depth = machine.CNN.getNumConvLayers();

	static int currentFilter = 0;
	static int currentDepth = 0;

	while (true) {
		cnnState.canvas.clear();
		cnnState.canvas.putConvolutionResultOnCanvas(
			machine, input, currentFilter, currentDepth);
		BeginDrawing();
		ClearBackground(RAYWHITE);
		const Layout galleryLayout = Layout::calculate();
		cnnState.canvas.position = galleryLayout.canvasPos;
		drawCanvas(cnnState.canvas, galleryLayout.cellSize);
		DrawText(
			TextFormat("Filter %d of %d  |  Depth %d of %d", currentFilter + 1,
					   numFilters, currentDepth + 1, depth),
			10, 10, 20, BLACK);
		DrawText("What one convolution filter sees in your drawing.", 10, 36,
				 16, DARKGRAY);
		DrawText("Left / Right: change filter    Up / Down: change depth    "
				 "Esc: back",
				 10, GetScreenHeight() - 30, 16, DARKGRAY);
		EndDrawing();

		// The gallery runs its own loop: honour the window's close button.
		if (WindowShouldClose()) {
			break;
		}

		if (IsKeyPressed(KEY_RIGHT)) {
			currentFilter = (currentFilter + 1) % numFilters;
		}
		if (IsKeyPressed(KEY_LEFT)) {
			currentFilter = (currentFilter - 1 + numFilters) % numFilters;
		}
		if (IsKeyPressed(KEY_UP)) {
			currentDepth = (currentDepth + 1) % depth;
		}
		if (IsKeyPressed(KEY_DOWN)) {
			currentDepth = (currentDepth - 1 + depth) % depth;
		}
		if (IsKeyPressed(KEY_ESCAPE)) {
			break;
		}
	}
	cnnState.canvas.clear();
}

static int epoch = 1;

// Number of passes over traindata/ for Ctrl+T.
static FlexBox &epochsPanel() {
	constexpr float maxEpochs = 100.0f;
	static FlexBox	panel("Training", raylib::Vector2());
	static bool		built = false;
	if (!built) {
		panel.add<Slider>(
			"Epochs", 1.0f, maxEpochs, 1.0f,
			[] { return static_cast<float>(epoch); },
			[](float value) {
				epoch = static_cast<int>(value);
				TraceLog(LOG_INFO, "Epochs set to: %d", epoch);
			},
			raylib::Vector2(210, 36));
		built = true;
	}
	return (panel);
}

static void handleKeyboardInput(Machine &machine) {
	if (!IsWindowFocused()) {
		return;
	}

	// Clear canvas
	if (IsKeyPressed(KEY_C)) {
		cnnState.canvas.clear();
		cnnState.isPredicting = false;
		TraceLog(LOG_INFO, "Canvas cleared");
	}

	// Train current digit — centre first so the model sees MNIST-aligned input.
	if (IsKeyPressed(KEY_T)) {
		cnnState.canvas.centreDigit();
		std::vector<float> input = cnnState.canvas.toVector();
		std::vector<float> target(10, 0.0f);
		target[cnnState.currentLabel] = 1.0f;

		// Train multiple times for better learning
		for (int i = 0; i < 10; ++i) {
			machine.CNN.train(input, target);
		}
		TraceLog(LOG_INFO, "Trained digit: %d", cnnState.currentLabel);
	}

	if (IsKeyDown(KEY_LEFT_CONTROL) && IsKeyDown(KEY_LEFT_SHIFT) &&
		IsKeyPressed(KEY_S)) {
		TraceLog(LOG_INFO, "Saved grid for training.");
		saveGrid();
	}

	if (IsKeyDown(KEY_LEFT_CONTROL) && IsKeyPressed(KEY_T)) {
		trainModel(machine, epoch);
		TraceLog(LOG_INFO, "Trained digit: %d", epoch);
	}

	// Conv on Grid Gallery
	if (IsKeyPressed(KEY_H)) {
		std::vector<float> input = cnnState.canvas.toVector();
		convuluctionGallery(machine, input);
		TraceLog(LOG_INFO, "Applied convolution on canvas");
	}

	// Predict — centre digit first so inference matches MNIST layout,
	// then run the network.
	if (IsKeyPressed(KEY_P)) {
		cnnState.canvas.centreDigit();
		std::vector<float> input = cnnState.canvas.toVector();
		cnnState.predictions = machine.CNN.feedForward(input);
		cnnState.isPredicting = true;

		// Find best prediction
		int	  maxIdx = 0;
		float maxVal = cnnState.predictions[0];
		for (int i = 1; i < 10; ++i) {
			if (cnnState.predictions[i] > maxVal) {
				maxVal = cnnState.predictions[i];
				maxIdx = i;
			}
		}
		TraceLog(LOG_INFO, "Predicted: %d (%.1f%% confidence)", maxIdx,
				 maxVal * 100);
	}

	// Reset network
	if (IsKeyPressed(KEY_R)) {
		const float learnRate = machine.CNN.getClassifier().getLearnRate();
		machine.CNN = ConvNeuralNetwork(
			machine.CNN.getInputWidth(), machine.CNN.getInputHeight(),
			machine.CNN.getNumFilters(), machine.CNN.getNumConvLayers(),
			machine.CNN.getKernelSize(),
			machine.CNN.getClassifier().getNumberOfHiddenNodes(),
			machine.CNN.getClassifier().getNumberOfOutputsNodes(),
			machine.CNN.getClassifier().getHiddenLayerLength());
		machine.CNN.getClassifier().setLearnRate(learnRate);
		cnnState.isPredicting = false;
		TraceLog(LOG_INFO, "CNN network reset");
	}

	// Change current label (0-9)
	for (int i = KEY_ZERO; i <= KEY_NINE; ++i) {
		if (IsKeyPressed(i)) {
			cnnState.currentLabel = i - KEY_ZERO;
			TraceLog(LOG_INFO, "Current label: %d", cnnState.currentLabel);
		}
	}

	// Save/Load model
	if (IsKeyDown(KEY_LEFT_CONTROL) && IsKeyPressed(KEY_S)) {
		try {
			ConvNeuralNetwork::serialize(machine.CNN, "ConvNeuralNetwork.json");
			TraceLog(LOG_INFO, "Model saved to CNN.json");
		} catch (const std::exception &error) {
			TraceLog(LOG_ERROR, "Save failed: %s", error.what());
		}
	}

	if (IsKeyDown(KEY_LEFT_CONTROL) && IsKeyPressed(KEY_L)) {
		try {
			machine.CNN =
				ConvNeuralNetwork::deserialize("ConvNeuralNetwork.json");
			cnnState.isPredicting = false;
			TraceLog(LOG_INFO, "Model loaded from CNN.json");
		} catch (const std::exception &error) {
			TraceLog(LOG_WARNING, "Load failed: %s", error.what());
		}
	}
}

int handleCNNState(Machine &machine) {
	SetExitKey(0);
	if (!isTyping(machine) && IsKeyPressed(KEY_ESCAPE)) {
		return STATE::MENU::MAIN;
	}

	FlexBox				 &epochs = epochsPanel();
	Button				 &back = backButton(machine);
	const raylib::Vector2 mouse = GetMousePosition();
	// Top-right, under the Back button; draggable between resizes.
	static PanelAnchor anchor;
	anchor.apply(epochs, [](raylib::Vector2 size) {
		return raylib::Vector2(GetScreenWidth() - size.x - 10.0f, 52.0f);
	});
	bool mouseOverUI = back.update(mouse, machine.focus);
	if (epochs.update(mouse, machine.focus)) mouseOverUI = true;

	// Compute layout ONCE per frame — this is the single source of truth for
	// cell size and canvas position. Nothing else may call
	// GetScreenWidth/Height or getCellSize() independently this frame.
	const Layout layout = Layout::calculate();

	// Always keep canvas position in sync with the current layout.
	// This handles window resizes automatically without any flag machinery.
	// The position is updated BEFORE input handling so the mouse coordinate
	// conversion in handleCanvasInput uses the exact same position that will
	// be used for rendering — the canvas never moves under the cursor.
	cnnState.canvas.position = layout.canvasPos;

	// Handle input — pass layout.cellSize so input and render use identical
	// values.
	if (!mouseOverUI) handleCanvasInput(cnnState.canvas, layout.cellSize);
	if (!isTyping(machine)) handleKeyboardInput(machine);

	// Render
	BeginDrawing();
	ClearBackground(RAYWHITE);

	// Title
	constexpr char TITLE[] = "Digit Recognition Training";
	const int	   titleSize = std::max(20, GetScreenWidth() / 40);
	const int	   titleWidth = MeasureText(TITLE, titleSize);
	DrawText(TITLE, (GetScreenWidth() - titleWidth) / 2, layout.titleY,
			 titleSize, BLACK);

	// Draw canvas
	drawCanvas(cnnState.canvas, layout.cellSize);

	// Draw predictions
	if (cnnState.isPredicting) {
		drawPredictions(cnnState.predictions, layout.predictionPos,
						!layout.showPredictionsSide);
	}

	// Instructions
	const int	   instrSize = std::max(14, GetScreenWidth() / 60);
	const Vector2 &instrPos = layout.instructionPos;
	const float	   lineSpacing = instrSize + 8;

	DrawText(TextFormat("Current Label: %d", cnnState.currentLabel), instrPos.x,
			 instrPos.y, instrSize + 2, DARKGREEN);
	// Grouped hints: "what" in a muted colour, keys in a stronger one.
	struct Hint {
		const char *group;
		const char *keys;
	};
	static constexpr Hint HINTS[] = {
		{"Draw   ", "LMB draw  |  RMB erase  |  C clear  |  0-9 pick label"},
		{"Model  ",
		 "P predict  |  T train on drawing  |  R reset  |  H gallery"},
		{"Files  ", "Ctrl+S save AI  |  Ctrl+L load AI  |  Ctrl+Shift+S add to "
					"dataset  |  Ctrl+T train on dataset"},
	};
	for (size_t i = 0; i < sizeof(HINTS) / sizeof(HINTS[0]); ++i) {
		const float y = instrPos.y + lineSpacing * static_cast<float>(i + 1);
		DrawText(HINTS[i].group, instrPos.x, y, instrSize, GRAY);
		DrawText(HINTS[i].keys, instrPos.x + MeasureText("Model  ", instrSize),
				 y, instrSize, DARKGRAY);
	}

	// Back button + epoch control
	back.draw();
	epochs.draw();

	DrawFPS(drawFpsPos.x, drawFpsPos.y);

	EndDrawing();
	return (machine.state);
}
