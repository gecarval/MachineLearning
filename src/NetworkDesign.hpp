#ifndef NETWORKDESIGN_HPP
#define NETWORKDESIGN_HPP

#include "CNN.hpp"
#include "FlexBox.hpp"

#include <cstddef>
#include <functional>
#include <string>

// Every setting of a ConvNeuralNetwork, as edited by the design panel.
struct CNNDesign {
	float		convLayers = 1.0f;
	float		filters = 8.0f;
	float		kernel = 5.0f;
	std::size_t convActivation = 0;
	float		hiddenLayers = 1.0f;
	float		neurons = 128.0f;
	std::size_t hiddenActivation = 0;
	std::size_t output = 0; // 0 = Softmax, i + 1 = activations()[i]
	float		convRate = 0.001f;
	float		classifierRate = 0.01f;

	static CNNDesign of(const ConvNeuralNetwork &cnn);

	bool		sameShape(const CNNDesign &other) const;
	std::size_t pooledSide(std::size_t side) const;
	std::size_t weightCount(std::size_t side, std::size_t outputs) const;
	std::string describe(std::size_t side, std::size_t outputs) const;
	// Call only when pooledSide(side) > 0.
	ConvNeuralNetwork build(std::size_t side, std::size_t outputs) const;
	void			  applyRates(ConvNeuralNetwork &cnn) const;
};

struct DesignPanelHooks {
	std::function<std::string()> summary;
	std::function<void()>		 build;
	std::function<void()>		 ratesChanged;
};

// Titled "Network design" panel, hidden until setVisible(true).
void fillDesignPanel(FlexBox &panel, CNNDesign &design,
					 const DesignPanelHooks &hooks);

#endif // NETWORKDESIGN_HPP
