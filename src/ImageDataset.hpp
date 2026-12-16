#ifndef IMAGEDATASET_HPP
#define IMAGEDATASET_HPP

#include "raylib.h"

#include <atomic>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

// root/<class>/*.png|jpg|jpeg|bmp as grayscale, centre-cropped inputs
// (0..1), decoded on background threads: call poll() until it returns true.
class ImageDataset {
  public:
	struct Sample {
		std::vector<float> pixels;
		std::size_t		   label;
		std::string		   path;
	};

  private:
	struct File {
		std::string path;
		std::size_t label;
	};

	std::string						 _root;
	std::size_t						 _inputSize = 64;
	std::vector<std::string>		 _classes;
	std::vector<File>				 _files;
	std::vector<std::vector<Sample>> _parts; // one per worker
	std::vector<std::thread>		 _workers;
	std::atomic<std::size_t>		 _done{0};
	std::atomic<std::size_t>		 _skipped{0};
	std::atomic<bool>				 _cancel{false};
	bool							 _loaded = false;
	std::vector<Sample>				 _train;
	std::vector<Sample>				 _validation;
	std::string						 _error;

	void stop();
	void work(std::size_t worker, std::size_t workers);
	void split(std::vector<Sample> samples);

  public:
	static constexpr double validationShare = 0.1;

	ImageDataset() = default;
	ImageDataset(const ImageDataset &) = delete;
	ImageDataset &operator=(const ImageDataset &) = delete;
	~ImageDataset();

	bool scan(const std::string &root, std::size_t perClass,
			  std::size_t inputSize);
	bool poll();

	float							progress() const noexcept;
	bool							isLoaded() const noexcept;
	bool							empty() const noexcept;
	std::size_t						inputSize() const noexcept;
	std::size_t						skipped() const noexcept;
	const std::string			   &error() const noexcept;
	const std::vector<std::string> &classes() const noexcept;
	const std::vector<Sample>	   &train() const noexcept;
	const std::vector<Sample>	   &validation() const noexcept;

	static std::vector<float> toInput(const Image &image, std::size_t size);
	static bool				  isImageFile(const std::string &path);
};

#endif // IMAGEDATASET_HPP
