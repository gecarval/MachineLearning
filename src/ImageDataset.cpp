#include "ImageDataset.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <random>

namespace fs = std::filesystem;

bool ImageDataset::isImageFile(const std::string &path) {
	std::string extension = fs::path(path).extension().string();
	std::transform(extension.begin(), extension.end(), extension.begin(),
				   [](unsigned char c) { return std::tolower(c); });
	return extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
		   extension == ".bmp";
}

ImageDataset::~ImageDataset() {
	stop();
}

void ImageDataset::stop() {
	_cancel = true;
	for (std::thread &worker : _workers) worker.join();
	_workers.clear();
	_cancel = false;
}

bool ImageDataset::scan(const std::string &root, std::size_t perClass,
						std::size_t inputSize) {
	stop();
	_root = root;
	_inputSize = inputSize;
	_classes.clear();
	_files.clear();
	_parts.clear();
	_train.clear();
	_validation.clear();
	_error.clear();
	_done = 0;
	_skipped = 0;
	_loaded = false;

	std::error_code error;
	if (!fs::is_directory(root, error)) {
		_error = "Folder " + root + "/ not found";
		return false;
	}
	std::vector<fs::path> classFolders;
	for (const fs::directory_entry &entry : fs::directory_iterator(root, error))
		if (entry.is_directory()) classFolders.push_back(entry.path());
	std::sort(classFolders.begin(), classFolders.end());

	for (const fs::path &folder : classFolders) {
		std::vector<std::string> images;
		for (const fs::directory_entry &entry :
			 fs::directory_iterator(folder, error))
			if (entry.is_regular_file() && isImageFile(entry.path().string()))
				images.push_back(entry.path().string());
		if (images.empty()) continue;
		std::sort(images.begin(), images.end());
		// Fixed seed: the per-class cap picks the same photos every time.
		std::shuffle(images.begin(), images.end(), std::mt19937(7));
		images.resize(std::min(images.size(), perClass));
		const std::size_t label = _classes.size();
		_classes.push_back(folder.filename().string());
		for (const std::string &path : images) _files.push_back({path, label});
	}
	if (_classes.size() < 2) {
		_error = root + "/ needs at least 2 class folders with images";
		_files.clear();
		return false;
	}

	const std::size_t workers = std::clamp<std::size_t>(
		std::thread::hardware_concurrency(), 1, _files.size());
	_parts.resize(workers);
	for (std::size_t w = 0; w < workers; ++w)
		_workers.emplace_back(&ImageDataset::work, this, w, workers);
	return true;
}

void ImageDataset::work(std::size_t worker, std::size_t workers) {
	for (std::size_t i = worker; i < _files.size() && !_cancel; i += workers) {
		Image image = LoadImage(_files[i].path.c_str());
		if (image.data == nullptr) {
			_skipped++;
		} else {
			_parts[worker].push_back(
				{toInput(image, _inputSize), _files[i].label, _files[i].path});
			UnloadImage(image);
		}
		_done++;
	}
}

std::vector<float> ImageDataset::toInput(const Image &image, std::size_t size) {
	Image copy = ImageCopy(image);
	ImageFormat(&copy, PIXELFORMAT_UNCOMPRESSED_GRAYSCALE);
	const int side = std::min(copy.width, copy.height);
	ImageCrop(&copy,
			  Rectangle{static_cast<float>((copy.width - side) / 2),
						static_cast<float>((copy.height - side) / 2),
						static_cast<float>(side), static_cast<float>(side)});
	ImageResize(&copy, static_cast<int>(size), static_cast<int>(size));
	const unsigned char *bytes = static_cast<unsigned char *>(copy.data);
	std::vector<float>	 pixels(size * size);
	for (std::size_t i = 0; i < pixels.size(); ++i)
		pixels[i] = bytes[i] / 255.0f;
	UnloadImage(copy);
	return pixels;
}

bool ImageDataset::poll() {
	if (_loaded || _files.empty() || _done < _files.size()) return _loaded;
	stop();
	std::vector<Sample> samples;
	for (std::vector<Sample> &part : _parts)
		for (Sample &sample : part) samples.push_back(std::move(sample));
	_parts.clear();
	// Worker order varies; sort so the split is the same every time.
	std::sort(samples.begin(), samples.end(),
			  [](const Sample &a, const Sample &b) { return a.path < b.path; });
	split(std::move(samples));
	_loaded = true;
	return true;
}

void ImageDataset::split(std::vector<Sample> samples) {
	std::shuffle(samples.begin(), samples.end(), std::mt19937(42));
	std::vector<std::size_t> perClass(_classes.size(), 0);
	for (const Sample &sample : samples) perClass[sample.label]++;
	std::vector<std::size_t> held(_classes.size(), 0);
	for (Sample &sample : samples) {
		const std::size_t total = perClass[sample.label];
		const std::size_t keep =
			total < 2 ? 0 : std::max<std::size_t>(1, total * validationShare);
		if (held[sample.label] < keep) {
			held[sample.label]++;
			_validation.push_back(std::move(sample));
		} else {
			_train.push_back(std::move(sample));
		}
	}
}

float ImageDataset::progress() const noexcept {
	return _files.empty() ? 0.0f : static_cast<float>(_done) / _files.size();
}

bool ImageDataset::isLoaded() const noexcept {
	return _loaded;
}

bool ImageDataset::empty() const noexcept {
	return _train.empty();
}

std::size_t ImageDataset::inputSize() const noexcept {
	return _inputSize;
}

std::size_t ImageDataset::skipped() const noexcept {
	return _skipped;
}

const std::string &ImageDataset::error() const noexcept {
	return _error;
}

const std::vector<std::string> &ImageDataset::classes() const noexcept {
	return _classes;
}

const std::vector<ImageDataset::Sample> &ImageDataset::train() const noexcept {
	return _train;
}

const std::vector<ImageDataset::Sample> &
ImageDataset::validation() const noexcept {
	return _validation;
}
