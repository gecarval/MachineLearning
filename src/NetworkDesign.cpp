#include "NetworkDesign.hpp"

#include "Button.hpp"
#include "Dropdown.hpp"
#include "Label.hpp"
#include "Machine.hpp"
#include "Slider.hpp"

namespace {

std::size_t whole(float value) {
	return static_cast<std::size_t>(value);
}

std::vector<std::string> outputNames() {
	std::vector<std::string> names = {"Softmax"};
	for (const std::string &name : activationNames()) names.push_back(name);
	return names;
}

} // namespace

CNNDesign CNNDesign::of(const ConvNeuralNetwork &cnn) {
	const NeuralNetwork &fc = cnn.getClassifier();
	CNNDesign			 d;
	d.convLayers = static_cast<float>(cnn.getNumConvLayers());
	d.filters = static_cast<float>(cnn.getNumFilters());
	d.kernel = static_cast<float>(cnn.getKernelSize());
	d.convActivation = activationIndex(cnn.getConvActivationName());
	d.hiddenLayers = static_cast<float>(fc.getHiddenLayerLength());
	d.neurons = static_cast<float>(fc.getNumberOfHiddenNodes());
	d.hiddenActivation = activationIndex(fc.getHiddenActivationName());
	d.output =
		fc.isSoftmax() ? 0 : activationIndex(fc.getOutputActivationName()) + 1;
	d.convRate = cnn.getConvLearnRate();
	d.classifierRate = fc.getLearnRate();
	return d;
}

bool CNNDesign::sameShape(const CNNDesign &o) const {
	return convLayers == o.convLayers && filters == o.filters &&
		   kernel == o.kernel && convActivation == o.convActivation &&
		   hiddenLayers == o.hiddenLayers && neurons == o.neurons &&
		   hiddenActivation == o.hiddenActivation && output == o.output;
}

std::size_t CNNDesign::pooledSide(std::size_t side) const {
	return ConvNeuralNetwork::pooledSide(side, whole(convLayers),
										 whole(kernel));
}

std::size_t CNNDesign::weightCount(std::size_t side,
								   std::size_t outputs) const {
	const std::size_t k = whole(kernel) * whole(kernel);
	const std::size_t f = whole(filters);
	const std::size_t n = whole(neurons);
	const std::size_t pooled = pooledSide(side);
	std::size_t count = (k + 1) * f + (whole(convLayers) - 1) * (k * f + 1) * f;
	count += (pooled * pooled * f + 1) * n;
	count += (whole(hiddenLayers) - 1) * (n + 1) * n;
	return count + (n + 1) * outputs;
}

std::string CNNDesign::describe(std::size_t side, std::size_t outputs) const {
	const std::size_t pooled = pooledSide(side);
	if (pooled == 0)
		return TextFormat("Too deep for %zux%zu images: use fewer conv layers "
						  "or a smaller kernel.",
						  side, side);
	const std::size_t conv = side - whole(convLayers) * (whole(kernel) - 1);
	return TextFormat("%zux%zu -> %d maps of %zux%zu -> pool %zux%zu -> %zu "
					  "values -> %d x %d neurons -> %zu. %zu weights.",
					  side, side, static_cast<int>(filters), conv, conv, pooled,
					  pooled, pooled * pooled * whole(filters),
					  static_cast<int>(hiddenLayers), static_cast<int>(neurons),
					  outputs, weightCount(side, outputs));
}

ConvNeuralNetwork CNNDesign::build(std::size_t side,
								   std::size_t outputs) const {
	ConvNeuralNetwork cnn(side, side, whole(filters), whole(convLayers),
						  whole(kernel), whole(neurons), outputs,
						  whole(hiddenLayers));
	cnn.setConvActivation(activations()[convActivation].name);
	NeuralNetwork &fc = cnn.getClassifier();
	fc.setHiddenLayerActivation(activations()[hiddenActivation].name);
	if (output > 0) {
		fc.enableSoftmax(false);
		fc.setOutputLayerActivation(activations()[output - 1].name);
	}
	applyRates(cnn);
	return cnn;
}

void CNNDesign::applyRates(ConvNeuralNetwork &cnn) const {
	cnn.setConvLearnRate(convRate);
	cnn.getClassifier().setLearnRate(classifierRate);
}

void fillDesignPanel(FlexBox &panel, CNNDesign &design,
					 const DesignPanelHooks &hooks) {
	constexpr float			  column = 220.0f;
	constexpr float			  gap = 6.0f;
	constexpr float			  width = column * 2 + 16.0f;
	constexpr raylib::Vector2 slider(column, 36.0f);
	constexpr raylib::Vector2 choice(column, 44.0f);
	CNNDesign				 *d = &design;
	auto					  rate = [d, hooks](float CNNDesign::*field) {
		return std::make_pair([d, field] { return learnRateIndex(d->*field); },
							  [d, field, hooks](std::size_t index) {
								  d->*field = learnRates()[index];
								  if (hooks.ratesChanged) hooks.ratesChanged();
							  });
	};

	FlexBox &columns = panel.add<FlexBox>("", raylib::Vector2(),
										  FlexBox::Direction::Row, 0.0f, 16.0f);
	FlexBox &conv = columns.add<FlexBox>("", raylib::Vector2(),
										 FlexBox::Direction::Column, 0.0f, gap);
	conv.add<Label>("Convolution (finds shapes)", column);
	conv.add<Slider>(
		"Conv layers", 1.0f, 4.0f, 1.0f, [d] { return d->convLayers; },
		[d](float value) { d->convLayers = value; }, slider);
	conv.add<Slider>(
		"Filters per layer", 1.0f, 32.0f, 1.0f, [d] { return d->filters; },
		[d](float value) { d->filters = value; }, slider);
	conv.add<Slider>(
		"Kernel size", 2.0f, 9.0f, 1.0f, [d] { return d->kernel; },
		[d](float value) { d->kernel = value; }, slider);
	conv.add<Dropdown>(
		"Conv activation", activationNames(), [d] { return d->convActivation; },
		[d](std::size_t index) { d->convActivation = index; }, choice);
	const auto convRate = rate(&CNNDesign::convRate);
	conv.add<Dropdown>("Conv learning rate", learnRateNames(), convRate.first,
					   convRate.second, choice);
	conv.layout();

	FlexBox &fc = columns.add<FlexBox>("", raylib::Vector2(),
									   FlexBox::Direction::Column, 0.0f, gap);
	fc.add<Label>("Classifier (decides the answer)", column);
	fc.add<Slider>(
		"Hidden layers", 1.0f, 4.0f, 1.0f, [d] { return d->hiddenLayers; },
		[d](float value) { d->hiddenLayers = value; }, slider);
	fc.add<Slider>(
		"Neurons per layer", 8.0f, 512.0f, 8.0f, [d] { return d->neurons; },
		[d](float value) { d->neurons = value; }, slider);
	fc.add<Dropdown>(
		"Hidden activation", activationNames(),
		[d] { return d->hiddenActivation; },
		[d](std::size_t index) { d->hiddenActivation = index; }, choice);
	fc.add<Dropdown>(
		"Output", outputNames(), [d] { return d->output; },
		[d](std::size_t index) { d->output = index; }, choice);
	const auto fcRate = rate(&CNNDesign::classifierRate);
	fc.add<Dropdown>("Classifier learning rate", learnRateNames(), fcRate.first,
					 fcRate.second, choice);
	fc.layout();
	columns.layout();

	panel.add<Label>(hooks.summary, width, 3);
	panel.add<Label>("Learning rates change right away. Everything else needs "
					 "Build, which starts from random weights.",
					 width, raylib::Color(GRAY));
	FlexBox &actions = panel.add<FlexBox>("", raylib::Vector2(),
										  FlexBox::Direction::Row, 0.0f, gap);
	const raylib::Vector2 half((width - gap) / 2.0f, 26.0f);
	actions.add<Button>("Build", hooks.build, half);
	actions.add<Button>("Close", [&panel] { panel.setVisible(false); }, half);
	actions.layout();
	panel.layout();
	panel.setVisible(false);
}
