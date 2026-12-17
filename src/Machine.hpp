#ifndef MACHINE_HPP
#define MACHINE_HPP

// INCLUDES
#include "Button.hpp"
#include "CNN.hpp"
#include "Camera2D.hpp"
#include "FlexBox.hpp"
#include "Focus.hpp"
#include "Perceptron.hpp"
#include "Vector2.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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
	enum GAME { PERCEPTRON = 2, NEURALNETWORK, CNN, FREETRAINING };
};

struct Resolution {
	int width;
	int height;

	std::string toString() const {
		return std::to_string(width) + "x" + std::to_string(height);
	}
};

// Short message shown at the bottom of the screen (see notify()).
struct Notice {
	std::string text;
	bool		error = false;
	double		until = 0.0;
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
	Focus  focus;
	Notice notice;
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
void	  notify(Machine &machine, const std::string &text, bool error = false);
void	  drawNotice(const Machine &machine);
void fillHelpPanel(FlexBox &panel, const std::vector<std::string> &paragraphs);
Button					 &backButton(Machine &machine);
const std::vector<float> &learnRates();
std::vector<std::string>  learnRateNames();
std::size_t				  learnRateIndex(float rate);
std::vector<std::string>  activationNames();
std::size_t				  activationIndex(const std::string &name);
bool					  isTyping(const Machine &machine);
int						  handlePerceptronState(Machine &machine);
int						  handleNeuralNetworkState(Machine &machine);
int						  handleMenuState(Machine &machine);
int						  handleCNNState(Machine &machine);
int						  handleFreeTrainingState(Machine &machine);

#endif
