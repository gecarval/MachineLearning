#include "Checkbox.hpp"
#include "Dropdown.hpp"
#include "FlexBox.hpp"
#include "Label.hpp"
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

	// Canvas and prediction bars side by side, left of the "Digit tools"
	// panel; the canvas shrinks to fit small windows, and the bars switch
	// to their compact size when space is short.
	static Layout calculate() {
		Layout layout;

		constexpr float RESERVED_RIGHT = 280.0f; // the tools panel
		constexpr float PADDING = 20.0f;
		constexpr float TITLE_HEIGHT = 60.0f;
		constexpr float BOTTOM_HEIGHT = 70.0f;	   // hints under the canvas
		constexpr float FULL_PREDICTIONS = 300.0f; // width of the bars
		constexpr float COMPACT_PREDICTIONS = 190.0f;
		constexpr float FULL_PREDICTIONS_HEIGHT = 420.0f;
		constexpr float MIN_CANVAS = 280.0f;
		constexpr float MIN_CELL = 6.0f;

		const float usableW = GetScreenWidth() - RESERVED_RIGHT;
		const float screenH = static_cast<float>(GetScreenHeight());
		const float availableHeight = screenH - TITLE_HEIGHT - BOTTOM_HEIGHT;

		const bool roomy =
			usableW - FULL_PREDICTIONS - 3 * PADDING >= MIN_CANVAS &&
			availableHeight >= FULL_PREDICTIONS_HEIGHT;
		layout.showPredictionsSide = roomy; // false: compact bars
		const float predictionWidth =
			roomy ? FULL_PREDICTIONS : COMPACT_PREDICTIONS;

		const float fit =
			std::min(usableW - predictionWidth - 3 * PADDING, availableHeight) /
			CanvasConfig::GRID_SIZE;
		layout.cellSize =
			std::max(MIN_CELL, std::min(fit, CanvasConfig::getCellSize()));
		layout.canvasSize = layout.cellSize * CanvasConfig::GRID_SIZE;
		layout.titleY = 20.0f;

		const float totalWidth = layout.canvasSize + PADDING + predictionWidth;
		layout.canvasPos.x = std::max(PADDING, (usableW - totalWidth) / 2.0f);
		layout.canvasPos.y =
			TITLE_HEIGHT +
			std::max(0.0f, (availableHeight - layout.canvasSize) / 2.0f);
		layout.predictionPos.x =
			layout.canvasPos.x + layout.canvasSize + PADDING;
		layout.predictionPos.y = layout.canvasPos.y;

		layout.instructionPos.x = PADDING;
		layout.instructionPos.y = screenH - BOTTOM_HEIGHT + 10.0f;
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

// Space for the "Prediction: N" headline above the bars.
constexpr float PREDICTION_HEADER = 30.0f;

static void drawPredictions(const std::vector<float> &predictions,
							Vector2 position, bool compact) {
	const float BAR_WIDTH = compact ? 110.0f : 200.0f;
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

	// Headline: the answer first, the full distribution below it. (It used
	// to sit 30px above the area, on top of the screen title.)
	DrawText(TextFormat("Prediction: %d  (%.1f%%)", maxIdx, maxVal * 100.0f),
			 position.x, position.y, titleSize, DARKBLUE);

	for (int i = 0; i < 10; ++i) {
		const float yPos =
			position.y + PREDICTION_HEADER + i * (BAR_HEIGHT + SPACING);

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

// Returns true when the drawing changed this frame.
static bool handleCanvasInput(Canvas &canvas, float cellSize) {
	if (!IsWindowFocused()) {
		return (false);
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
			return (true);
		}

		// Erase with a hard square brush (right mouse button).
		if (IsMouseButtonDown(MOUSE_RIGHT_BUTTON)) {
			const int R = CanvasConfig::BRUSH_RADIUS;
			for (int dy = -R; dy <= R; ++dy) {
				for (int dx = -R; dx <= R; ++dx) {
					canvas.setPixel(gridX + dx, gridY + dy, 0.0f);
				}
			}
			return (true);
		}
	}
	return (false);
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

// What a dataset training run did, for the notice shown afterwards.
struct TrainResult {
	long  images = 0; // images in traindata/ (0: nothing to train on)
	bool  cancelled = false;
	float accuracy = 0.0f; // share guessed right during the last epoch
};

TrainResult trainModel(Machine &machine, const int epoch) {
	TrainResult													   result;
	std::vector<std::pair<std::vector<float>, std::vector<float>>> trainingData;
	loadTrainingData(trainingData);
	result.images = static_cast<long>(trainingData.size());
	if (trainingData.empty()) {
		return (result);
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
					result.cancelled = true;
					return (result);
				}
				EndDrawing();
			}
		}
	}
	// Mean accuracy over the last epoch's buckets.
	const long first =
		std::max<long>(0, static_cast<long>(history.accuracy.size()) -
							  history.bucketsPerEpoch);
	float sum = 0.0f;
	for (long b = first; b < static_cast<long>(history.accuracy.size()); ++b)
		sum += history.accuracy[b];
	const long count = static_cast<long>(history.accuracy.size()) - first;
	result.accuracy = count > 0 ? sum / count : 0.0f;
	return (result);
}

// Saves the drawing as traindata/<label>/image_NNNNN.png; returns the file
// name, or "" if it could not be written.
std::string saveGrid(void) {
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
		return ("");
	}
	for (int number = 0; number < 100000; number++) {
		// Pad to 5 digits to match loadTrainingData expectations.
		const std::string num = std::to_string(number);
		const std::string pad = std::string(5 - num.length(), '0');
		const std::string filename =
			directory + subdirectory + "/image_" + pad + num + ".png";
		if (!std::filesystem::exists(filename)) {
			cnnState.canvas.exportImageCanvas(filename);
			return (std::filesystem::exists(filename) ? filename : "");
		}
	}
	return ("");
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
		DrawText(TextFormat("Filter %d of %d  |  Depth %d of %d",
							currentFilter + 1, numFilters, currentDepth + 1,
							depth),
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

static int		   epoch = 1;
static bool		   livePredict = true;
static const char *MODEL_FILE = "ConvNeuralNetwork.json";

// What the network sees: the drawing centred like MNIST digits. Works on a
// copy, so the drawing never jumps under the pen.
static std::vector<float> centredInput() {
	Canvas copy = cnnState.canvas;
	copy.centreDigit();
	return (copy.toVector());
}

static bool canvasIsEmpty() {
	for (float value : cnnState.canvas.toVector())
		if (value > 0.01f) return (false);
	return (true);
}

static void predict(Machine &machine) {
	if (canvasIsEmpty()) {
		cnnState.isPredicting = false;
		return;
	}
	cnnState.predictions = machine.CNN.feedForward(centredInput());
	cnnState.isPredicting = cnnState.predictions.size() == 10;
}

static void clearCanvas() {
	cnnState.canvas.clear();
	cnnState.isPredicting = false;
}

static void trainOnDrawing(Machine &machine) {
	if (canvasIsEmpty())
		return notify(machine, "Draw a digit first, then train on it", true);
	const std::vector<float> input = centredInput();
	std::vector<float>		 target(10, 0.0f);
	target[cnnState.currentLabel] = 1.0f;
	// A few passes so one drawing makes a visible difference.
	for (int i = 0; i < 10; ++i) machine.CNN.train(input, target);
	predict(machine);
	notify(machine,
		   TextFormat("Trained: this drawing is a %d", cnnState.currentLabel));
}

static void addToDataset(Machine &machine) {
	if (canvasIsEmpty())
		return notify(machine, "Draw a digit first, then add it", true);
	const std::string file = saveGrid();
	if (file.empty())
		return notify(machine, "Could not write to traindata/", true);
	notify(machine, TextFormat("Saved as %s", file.c_str()));
}

static void trainOnDataset(Machine &machine) {
	const TrainResult result = trainModel(machine, epoch);
	if (result.images == 0)
		return notify(machine,
					  "No dataset in traindata/: export MNIST with "
					  "python_db/image.py (see README) or use 'Add to dataset'",
					  true);
	predict(machine);
	if (result.cancelled) return notify(machine, "Training cancelled");
	notify(machine, TextFormat("Trained on %ld images x %d epoch(s): %.1f%% "
							   "right in the last epoch",
							   result.images, epoch, result.accuracy * 100.0f));
}

constexpr std::size_t DIGITS = 10;

// Shape chosen in the design panel; applied by Build.
struct Design {
	float		convLayers = 1.0f;
	float		filters = 8.0f;
	float		kernel = 5.0f;
	std::size_t convActivation = 0;
	float		hiddenLayers = 1.0f;
	float		neurons = 128.0f;
	std::size_t hiddenActivation = 0;
	std::size_t output = 0; // 0 = Softmax, i + 1 = activations()[i]
};

static Design design;

static std::size_t side() {
	return (CanvasConfig::GRID_SIZE);
}

static std::size_t whole(float value) {
	return (static_cast<std::size_t>(value));
}

static std::vector<std::string> outputNames() {
	std::vector<std::string> names = {"Softmax"};
	for (const std::string &name : activationNames()) names.push_back(name);
	return (names);
}

static Design designOf(const ConvNeuralNetwork &cnn) {
	const NeuralNetwork &fc = cnn.getClassifier();
	return (Design{static_cast<float>(cnn.getNumConvLayers()),
				   static_cast<float>(cnn.getNumFilters()),
				   static_cast<float>(cnn.getKernelSize()),
				   activationIndex(cnn.getConvActivationName()),
				   static_cast<float>(fc.getHiddenLayerLength()),
				   static_cast<float>(fc.getNumberOfHiddenNodes()),
				   activationIndex(fc.getHiddenActivationName()),
				   fc.isSoftmax()
					   ? 0
					   : activationIndex(fc.getOutputActivationName()) + 1});
}

static bool sameDesign(const Design &a, const Design &b) {
	return (a.convLayers == b.convLayers && a.filters == b.filters &&
			a.kernel == b.kernel && a.convActivation == b.convActivation &&
			a.hiddenLayers == b.hiddenLayers && a.neurons == b.neurons &&
			a.hiddenActivation == b.hiddenActivation && a.output == b.output);
}

static std::size_t pooledSide(const Design &d) {
	return (ConvNeuralNetwork::pooledSide(side(), whole(d.convLayers),
										  whole(d.kernel)));
}

static std::size_t weightCount(const Design &d) {
	const std::size_t k = whole(d.kernel) * whole(d.kernel);
	const std::size_t f = whole(d.filters);
	const std::size_t n = whole(d.neurons);
	const std::size_t flat = pooledSide(d) * pooledSide(d) * f;
	std::size_t		  count =
		(k + 1) * f + (whole(d.convLayers) - 1) * (k * f + 1) * f;
	count += (flat + 1) * n + (whole(d.hiddenLayers) - 1) * (n + 1) * n;
	return (count + (n + 1) * DIGITS);
}

static std::string designSummary(const Machine &machine) {
	const std::size_t pooled = pooledSide(design);
	if (pooled == 0)
		return (TextFormat("Too deep for %zux%zu drawings: use fewer conv "
						   "layers or a smaller kernel.",
						   side(), side()));
	const std::size_t conv =
		side() - whole(design.convLayers) * (whole(design.kernel) - 1);
	return (std::string(TextFormat(
				"%zux%zu -> %d maps of %zux%zu -> pool %zux%zu -> %zu values "
				"-> %d x %d neurons -> 10. %zu weights. ",
				side(), side(), static_cast<int>(design.filters), conv, conv,
				pooled, pooled, pooled * pooled * whole(design.filters),
				static_cast<int>(design.hiddenLayers),
				static_cast<int>(design.neurons), weightCount(design))) +
			(sameDesign(design, designOf(machine.CNN))
				 ? "This is the network in use."
				 : "Press Build to use this design."));
}

static bool makeNetwork(Machine &machine, const Design &d) {
	if (pooledSide(d) == 0) return (false);
	const NeuralNetwork &old = machine.CNN.getClassifier();
	ConvNeuralNetwork cnn(side(), side(), whole(d.filters), whole(d.convLayers),
						  whole(d.kernel), whole(d.neurons), DIGITS,
						  whole(d.hiddenLayers));
	cnn.setConvLearnRate(machine.CNN.getConvLearnRate());
	cnn.setConvActivation(activations()[d.convActivation].name);
	NeuralNetwork &fc = cnn.getClassifier();
	fc.setLearnRate(old.getLearnRate());
	fc.setHiddenLayerActivation(activations()[d.hiddenActivation].name);
	if (d.output > 0) {
		fc.enableSoftmax(false);
		fc.setOutputLayerActivation(activations()[d.output - 1].name);
	}
	machine.CNN = std::move(cnn);
	predict(machine);
	return (true);
}

static void resetModel(Machine &machine) {
	makeNetwork(machine, designOf(machine.CNN));
	notify(machine, "Model reset: it has forgotten everything");
}

static void buildDesign(Machine &machine) {
	if (!makeNetwork(machine, design))
		return notify(machine, designSummary(machine), true);
	notify(machine, "New network built: train it to see how it does");
}

static void saveModel(Machine &machine) {
	try {
		ConvNeuralNetwork::serialize(machine.CNN, MODEL_FILE);
		notify(machine, TextFormat("Model saved to %s", MODEL_FILE));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Save failed: %s", error.what()), true);
	}
}

static void loadModel(Machine &machine) {
	if (!std::filesystem::exists(MODEL_FILE))
		return notify(machine,
					  TextFormat("No saved model yet (%s): train one and Save",
								 MODEL_FILE),
					  true);
	try {
		machine.CNN = ConvNeuralNetwork::deserialize(MODEL_FILE);
		design = designOf(machine.CNN);
		predict(machine);
		notify(machine, TextFormat("Model loaded from %s", MODEL_FILE));
	} catch (const std::exception &error) {
		notify(machine, TextFormat("Load failed: %s", error.what()), true);
	}
}

static void openGallery(Machine &machine) {
	convuluctionGallery(machine, cnnState.canvas.toVector());
}

static std::vector<std::string> digitNames() {
	std::vector<std::string> names;
	for (int digit = 0; digit < 10; ++digit)
		names.push_back(std::to_string(digit));
	return (names);
}

static FlexBox &helpPanel() {
	static FlexBox panel("How to use", raylib::Vector2());
	static bool	   built = false;
	if (!built) {
		fillHelpPanel(
			panel,
			{"Draw a digit (0-9) in the black square with the left mouse "
			 "button; the right button erases.",
			 "The bars show how sure the network is about each digit. With "
			 "'Live prediction' on they update as you draw.",
			 "The network starts untrained, so its first guesses are "
			 "random. Teach it: choose the correct answer and press 'Train on "
			 "this drawing', or train on the MNIST dataset (export it into "
			 "traindata/ as the README explains).",
			 "Save keeps what it learned; Load brings it back next time.",
			 "Design network (N) changes every part of the CNN: conv layers, "
			 "filters, kernel size, the classifier and the activation "
			 "functions."});
		built = true;
	}
	return (panel);
}

static FlexBox &designPanel(Machine &machine) {
	constexpr float			  column = 220.0f;
	constexpr float			  gap = 6.0f;
	constexpr float			  width = column * 2 + 16.0f;
	constexpr raylib::Vector2 slider(column, 36.0f);
	constexpr raylib::Vector2 choice(column, 44.0f);
	static FlexBox			  panel("Network design", raylib::Vector2(),
									FlexBox::Direction::Column, 8.0f, gap);
	static bool				  built = false;
	if (built) return (panel);
	FlexBox &columns = panel.add<FlexBox>("", raylib::Vector2(),
										  FlexBox::Direction::Row, 0.0f, 16.0f);
	FlexBox &conv = columns.add<FlexBox>("", raylib::Vector2(),
										 FlexBox::Direction::Column, 0.0f, gap);
	conv.add<Label>("Convolution (finds strokes)", column);
	conv.add<Slider>(
		"Conv layers", 1.0f, 4.0f, 1.0f, [] { return design.convLayers; },
		[](float value) { design.convLayers = value; }, slider);
	conv.add<Slider>(
		"Filters per layer", 1.0f, 32.0f, 1.0f, [] { return design.filters; },
		[](float value) { design.filters = value; }, slider);
	conv.add<Slider>(
		"Kernel size", 2.0f, 9.0f, 1.0f, [] { return design.kernel; },
		[](float value) { design.kernel = value; }, slider);
	conv.add<Dropdown>(
		"Conv activation", activationNames(),
		[] { return design.convActivation; },
		[](std::size_t index) { design.convActivation = index; }, choice);
	conv.add<Dropdown>(
		"Conv learning rate", learnRateNames(),
		[&machine] { return learnRateIndex(machine.CNN.getConvLearnRate()); },
		[&machine](std::size_t index) {
			machine.CNN.setConvLearnRate(learnRates()[index]);
		},
		choice);
	conv.layout();
	FlexBox &fc = columns.add<FlexBox>("", raylib::Vector2(),
									   FlexBox::Direction::Column, 0.0f, gap);
	fc.add<Label>("Classifier (decides the digit)", column);
	fc.add<Slider>(
		"Hidden layers", 1.0f, 4.0f, 1.0f, [] { return design.hiddenLayers; },
		[](float value) { design.hiddenLayers = value; }, slider);
	fc.add<Slider>(
		"Neurons per layer", 8.0f, 512.0f, 8.0f, [] { return design.neurons; },
		[](float value) { design.neurons = value; }, slider);
	fc.add<Dropdown>(
		"Hidden activation", activationNames(),
		[] { return design.hiddenActivation; },
		[](std::size_t index) { design.hiddenActivation = index; }, choice);
	fc.add<Dropdown>(
		"Output", outputNames(), [] { return design.output; },
		[](std::size_t index) { design.output = index; }, choice);
	fc.add<Dropdown>(
		"Classifier learning rate", learnRateNames(),
		[&machine] {
			return learnRateIndex(machine.CNN.getClassifier().getLearnRate());
		},
		[&machine](std::size_t index) {
			machine.CNN.getClassifier().setLearnRate(learnRates()[index]);
		},
		choice);
	fc.layout();
	columns.layout();
	panel.add<Label>([&machine] { return designSummary(machine); }, width, 3);
	panel.add<Label>("Learning rates change right away. Everything else needs "
					 "Build, which starts from random weights.",
					 width, raylib::Color(GRAY));
	FlexBox &actions = panel.add<FlexBox>("", raylib::Vector2(),
										  FlexBox::Direction::Row, 0.0f, gap);
	const raylib::Vector2 half((width - gap) / 2.0f, 26.0f);
	actions.add<Button>("Build", [&machine] { buildDesign(machine); }, half);
	actions.add<Button>("Close", [] { panel.setVisible(false); }, half);
	actions.layout();
	panel.layout();
	panel.setVisible(false);
	built = true;
	return (panel);
}

static void openDesign(Machine &machine) {
	design = designOf(machine.CNN);
	designPanel(machine).setVisible(true);
}

static FlexBox &toolsPanel(Machine &machine) {
	constexpr float			  width = 240.0f;
	constexpr float			  gap = 6.0f;
	constexpr raylib::Vector2 buttonSize(width, 26.0f);
	constexpr raylib::Vector2 half((width - gap) / 2.0f, 26.0f);
	static FlexBox			  panel("Digit tools", raylib::Vector2(),
									FlexBox::Direction::Column, 8.0f, gap);
	static bool				  built = false;
	if (built) return (panel);
	auto row = [&]() -> FlexBox & {
		return panel.add<FlexBox>("", raylib::Vector2(),
								  FlexBox::Direction::Row, 0.0f, gap);
	};
	panel.add<Checkbox>(
		"Live prediction", [] { return livePredict; },
		[&machine](bool value) {
			livePredict = value;
			if (value) predict(machine);
		},
		raylib::Vector2(width, 22));
	FlexBox &look = row();
	look.add<Button>("Predict (P)", [&machine] { predict(machine); }, half);
	look.add<Button>("Clear (C)", [] { clearCanvas(); }, half);
	look.layout();
	panel.add<Dropdown>(
		"Correct answer (keys 0-9)", digitNames(),
		[] { return static_cast<std::size_t>(cnnState.currentLabel); },
		[](std::size_t index) {
			cnnState.currentLabel = static_cast<int>(index);
		},
		raylib::Vector2(width, 44));
	panel.add<Button>(
		"Train on this drawing (T)", [&machine] { trainOnDrawing(machine); },
		buttonSize);
	panel.add<Button>(
		"Add to dataset (Ctrl+Shift+S)", [&machine] { addToDataset(machine); },
		buttonSize);
	panel.add<Slider>(
		"Epochs", 1.0f, 100.0f, 1.0f, [] { return static_cast<float>(epoch); },
		[](float value) { epoch = static_cast<int>(value); },
		raylib::Vector2(width, 36));
	panel.add<Button>(
		"Train on dataset (Ctrl+T)", [&machine] { trainOnDataset(machine); },
		buttonSize);
	FlexBox &files = row();
	files.add<Button>(
		"Save (Ctrl+S)", [&machine] { saveModel(machine); }, half);
	files.add<Button>(
		"Load (Ctrl+L)", [&machine] { loadModel(machine); }, half);
	files.layout();
	FlexBox &more = row();
	more.add<Button>("Reset (R)", [&machine] { resetModel(machine); }, half);
	more.add<Button>("Filters (H)", [&machine] { openGallery(machine); }, half);
	more.layout();
	panel.add<Button>(
		"Design network (N)", [&machine] { openDesign(machine); }, buttonSize);
	panel.add<Button>("Help", [] { helpPanel().setVisible(true); }, buttonSize);
	panel.layout();
	built = true;
	return (panel);
}

static void handleKeyboardInput(Machine &machine) {
	if (!IsWindowFocused()) {
		return;
	}
	const bool ctrl = IsKeyDown(KEY_LEFT_CONTROL);
	const bool shift = IsKeyDown(KEY_LEFT_SHIFT);
	if (IsKeyPressed(KEY_C)) clearCanvas();
	if (IsKeyPressed(KEY_P)) predict(machine);
	if (IsKeyPressed(KEY_H)) openGallery(machine);
	if (IsKeyPressed(KEY_R)) resetModel(machine);
	if (IsKeyPressed(KEY_N)) openDesign(machine);
	if (IsKeyPressed(KEY_T)) {
		if (ctrl)
			trainOnDataset(machine);
		else
			trainOnDrawing(machine);
	}
	if (IsKeyPressed(KEY_S) && ctrl) {
		if (shift)
			addToDataset(machine);
		else
			saveModel(machine);
	}
	if (IsKeyPressed(KEY_L) && ctrl) loadModel(machine);
	for (int i = KEY_ZERO; i <= KEY_NINE; ++i) {
		if (IsKeyPressed(i)) cnnState.currentLabel = i - KEY_ZERO;
	}
}

// One line of guidance text.
static void drawHint(const char *text, float x, float y, int size,
					 Color color) {
	DrawText(text, static_cast<int>(x), static_cast<int>(y), size, color);
}

int handleCNNState(Machine &machine) {
	if (!isTyping(machine) && IsKeyPressed(KEY_ESCAPE)) {
		return STATE::MENU::MAIN;
	}

	FlexBox			  &tools = toolsPanel(machine);
	FlexBox			  &help = helpPanel();
	FlexBox			  &designer = designPanel(machine);
	static PanelAnchor designAnchor;
	static PanelAnchor toolsAnchor;
	static PanelAnchor helpAnchor;
	// Top-right, under the Back button; draggable between resizes.
	toolsAnchor.apply(tools, [](raylib::Vector2 size) {
		return raylib::Vector2(GetScreenWidth() - size.x - 10.0f, 52.0f);
	});
	// Left of the tools, over the (still empty) prediction area.
	helpAnchor.apply(help, [&tools](raylib::Vector2 size) {
		return raylib::Vector2(
			GetScreenWidth() - tools.getSize().x - size.x - 20.0f, 140.0f);
	});
	designAnchor.apply(designer, [](raylib::Vector2 size) {
		return raylib::Vector2((GetScreenWidth() - size.x) / 2.0f,
							   (GetScreenHeight() - size.y) / 2.0f);
	});
	Button				 &back = backButton(machine);
	const raylib::Vector2 mouse = GetMousePosition();
	bool				  mouseOverUI = back.update(mouse, machine.focus);
	if (designer.update(mouse, machine.focus)) mouseOverUI = true;
	if (help.update(mouse, machine.focus)) mouseOverUI = true;
	if (tools.update(mouse, machine.focus)) mouseOverUI = true;

	// Compute layout ONCE per frame: the single source of truth for cell
	// size and canvas position, so input and drawing agree.
	const Layout layout = Layout::calculate();
	cnnState.canvas.position = layout.canvasPos;

	const bool drew =
		!mouseOverUI && handleCanvasInput(cnnState.canvas, layout.cellSize);
	if (drew && livePredict) predict(machine);
	if (!isTyping(machine)) handleKeyboardInput(machine);

	// Render
	BeginDrawing();
	ClearBackground(RAYWHITE);

	// Title
	constexpr char TITLE[] = "Digit Recognition";
	const int	   titleSize = std::max(20, GetScreenWidth() / 40);
	const int	   titleWidth = MeasureText(TITLE, titleSize);
	DrawText(TITLE, (GetScreenWidth() - titleWidth) / 2, layout.titleY,
			 titleSize, BLACK);

	drawCanvas(cnnState.canvas, layout.cellSize);

	// Predictions, or what to do to get some.
	const Vector2 &pred = layout.predictionPos;
	if (cnnState.isPredicting) {
		drawPredictions(cnnState.predictions, pred,
						!layout.showPredictionsSide);
		const float legendY =
			pred.y + PREDICTION_HEADER +
			10 * (layout.showPredictionsSide ? 35.0f : 28.0f) + 6;
		drawHint("Green: the answer you chose", pred.x, legendY, 14, DARKGREEN);
		drawHint("Orange: the network's best guess", pred.x, legendY + 18, 14,
				 ORANGE);
	} else {
		drawHint("Draw a digit in the black square.", pred.x, pred.y, 18,
				 DARKGRAY);
		drawHint(livePredict ? "The network's guesses will appear here."
							 : "Then press Predict (P).",
				 pred.x, pred.y + 26, 16, GRAY);
	}

	// Short reminder at the bottom; every action is also a button.
	const int	   instrSize = std::max(14, GetScreenWidth() / 70);
	const Vector2 &instrPos = layout.instructionPos;
	DrawText(TextFormat("Correct answer: %d", cnnState.currentLabel),
			 instrPos.x, instrPos.y, instrSize + 2, DARKGREEN);
	drawHint("Left mouse: draw    Right mouse: erase    Esc: back to the menu",
			 instrPos.x, instrPos.y + instrSize + 10, instrSize, DARKGRAY);

	tools.draw();
	tools.drawOverlay();
	help.draw();
	designer.draw();
	designer.drawOverlay();
	back.draw();
	drawNotice(machine);

	DrawFPS(drawFpsPos.x, drawFpsPos.y);

	EndDrawing();
	return (machine.state);
}
