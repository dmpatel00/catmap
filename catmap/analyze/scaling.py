from .analysis_base import ScalingPlot, ReactionModelWrapper
from . import labels as plot_labels


def _number(value, decimals):
    """Rounded number without trailing zeros: 1.50 -> '1.5', 2.00 -> '2'."""
    text = '%.*f' % (decimals, abs(value))
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return text


def scaling_equation(coefficients, descriptor_names, model=None, decimals=2):
    """Readable scaling relation, e.g. '0.67 E(O*) + 0.67 E(CO*) + 1.83 eV'.
    `coefficients` are those of the descriptors followed by the constant."""
    if decimals is None:
        decimals = 2
    terms = []  # (sign, text)
    for c, name in zip(coefficients, descriptor_names):
        c = round(float(c), decimals)
        if c == 0:
            continue
        energy = 'E(%s)' % plot_labels.species_label(name, model)
        number = _number(c, decimals)
        terms.append((c < 0, energy if number == '1' else number + ' ' + energy))
    const = round(float(coefficients[-1]), decimals)
    if const != 0 or not terms:
        terms.append((const < 0, _number(const, decimals)))
    text = ''
    for i, (negative, term) in enumerate(terms):
        if i == 0:
            text = ('\u2212' if negative else '') + term
        else:
            text += (' \u2212 ' if negative else ' + ') + term
    return text + ' [eV]'


class ScalingAnalysis(ScalingPlot, ReactionModelWrapper):
    """
    .. todo:: __doc__
    """
    def __init__(self, reaction_model):
        self._rxm = reaction_model
        self.scaling_mode = 'linear'
        ScalingPlot.__init__(self, self.descriptor_names,
                             self.descriptor_dict, self.surface_names,
                             self.parameter_dict,
                             self.plotter_scaling_function,
                             self.plotter_x_axis_function)

    def plotter_scaling_function(self, descriptors, **kwargs):
        """
        .. todo:: __doc__
        """
        descriptors = list(descriptors)
        return self.scaler.get_electronic_energies(descriptors, **kwargs)

    def plotter_x_axis_function(self, descriptors, **kwargs):
        """
        .. todo:: __doc__
        """
        if self.scaling_mode == 'linear':
            x_dict = {}
            labels = {}
            if self.coefficient_matrix is None:
                C = self.scaler.get_coefficient_matrix()
                self.coefficient_matrix = C
            else:
                C = self.coefficient_matrix
            for ads, c in zip(
                    self.adsorbate_names+self.transition_state_names, C):
                x_dict[ads] = sum(
                        [c[i]*a for i, a in enumerate(descriptors)]) + c[-1]
                labels[ads] = scaling_equation(
                    c, self.descriptor_names, self._rxm,
                    self.descriptor_decimal_precision)
            return x_dict, labels

    def get_error(self):
        """
        .. todo:: __doc__
        """
        if not self.scaling_error:
            self.plot(save=False)
        return self.scaling_error
