#ifndef MACHINE_HPP
#define MACHINE_HPP

// INCLUDES
#include "Button.hpp"
#include "CNN.hpp"
#include "Camera2D.hpp"
#include "Focus.hpp"
#include "Perceptron.hpp"
#include "Vector2.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

struct Line {
	float x;
	float m;
	float d;
};

struct STATE {
	enum MENU { MAIN, SETTING };
	enum GAME { PERCEPTRON = 2, NEURALNETWORK, CNN };
};

struct Resolution {
	int width;
	int height;

	std::string toString() const {
		return std::to_string(width) + "x" + std::to_string(height);
	}
};

struct Machine {
	int							 state;
	bool						 running = true;
	raylib::Camera2D			 camera;
	std::vector<raylib::Vector2> points;
	std::vector<float>			 desired;
	Perceptron					 brain;
	NeuralNetwork				 NN;
	ConvNeuralNetwork			 CNN;
	Line						 line;
	// Owner of the mouse/keyboard for the UI widgets of every screen.
	Focus focus;
};

// Places a titled (draggable) panel on first use and again whenever the
// window is resized; in between the user may drag it anywhere.
struct PanelAnchor {
	int width = 0;
	int height = 0;

	template <typename Panel, typename Place>
	void apply(Panel &panel, Place place) {
		if (width == GetScreenWidth() && height == GetScreenHeight()) return;
		width = GetScreenWidth();
		height = GetScreenHeight();
		panel.setPosition(place(panel.getSize()));
	}
};

// Universal Window Settings
constexpr raylib::Vector2 drawFpsPos(10.0f, 10.0f);

// Functions
float	  calcDeclive(float m, float x, float d);
Vector2	  createVector2(const float x, const float y);
Rectangle createRectangle(const Vector2 &pos, const Vector2 &size);
void	  updateDesired(Machine &machine);
Button	 &backButton(Machine &machine);
bool	  isTyping(const Machine &machine);
int		  handlePerceptronState(Machine &machine);
int		  handleNeuralNetworkState(Machine &machine);
int		  handleMenuState(Machine &machine);
int		  handleCNNState(Machine &machine);

#endif
