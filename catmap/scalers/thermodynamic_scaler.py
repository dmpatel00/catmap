from .scaler_base import *
import numpy as np

class ThermodynamicScaler(ScalerBase):
    """Scaler which uses temperature/pressure/potential as descriptors and 
    treates energetics as a constant"""
    def __init__(self,reaction_model=None):
        ScalerBase.__init__(self,reaction_model)

    def get_electronic_energies(self,descriptors):
        if len(self.surface_names) > 1: 
            raise IndexError('ThermodynamicScaler works only with a single '
                    'surface; use MultiSurfaceThermodynamicScaler for several.')

        if self.adsorbate_interaction_model not in [None,'ideal']:
            if not getattr(self.thermodynamics.adsorbate_interactions,'_parameterized',None):
                self.thermodynamics.adsorbate_interactions.parameterize_interactions() 

        energy_dict = {}
        for species in self.adsorbate_names+self.transition_state_names:
            energy_dict[species] = self.species_definitions[species]['formation_energy'][0]
        for species in self.gas_names+self.site_names:
            energy_dict[species] = self.species_definitions[species]['formation_energy']
        return energy_dict

    def _thermodynamic_descriptors(self,descriptors):
        """Names and values of the descriptors that are thermodynamic
        variables of the model (temperature, voltage, pressure, ...)."""
        return list(self.descriptor_names), list(descriptors)

    def get_thermodynamic_energies(self,descriptors,**kwargs):
        thermo_state = {}
        names, values = self._thermodynamic_descriptors(descriptors)
        #synchronize all thermodynamic varibles
        for var,val in zip(names,values):
            thermo_state[var] = val
            setattr(self,var,val)
        if 'pressure' in names:
            P = thermo_state['pressure']
        elif 'logPressure' in names:
            P = 10**thermo_state['logPressure']
        else:
            P = 1.

        if 'pressure' in names or 'logPressure' in names:
            if self.pressure_mode == 'static':
                #static pressure doesn't make sense if
                #pressure is a descriptor
                self.pressure_mode = 'concentration'

        self.pressure = P

        thermo_dict =  self.thermodynamics.get_thermodynamic_corrections(
                **kwargs)

        for key in self.site_names:
            if key not in thermo_dict:
                thermo_dict[key] = 0
        return thermo_dict

    def get_rxn_parameters(self,descriptors, *args, **kwargs):
        if self.adsorbate_interaction_model not in ['ideal',None]:
            params =  self.get_formation_energy_interaction_parameters(descriptors)
            return params
        else:
            params = self.get_formation_energy_parameters(descriptors)
            return params

    def get_formation_energy_parameters(self,descriptors):
        self.parameter_names = self.adsorbate_names + self.transition_state_names
        free_energy_dict = self.get_free_energies(descriptors)
        params =  [free_energy_dict[sp] for sp in self.adsorbate_names+self.transition_state_names]
        return params

    def get_formation_energy_interaction_parameters(self,descriptors):
        E_f = self.get_formation_energy_parameters(descriptors)
        if self.interaction_cross_term_names:
            param_names = self.adsorbate_names + self.interaction_cross_term_names
        else:
            param_names = self.adsorbate_names
        
        if not self.interaction_parameters:
            info = self.thermodynamics.adsorbate_interactions.get_interaction_info()
            params = [info[pi][0] for pi in param_names]
            params_valid = []
            for p,pname in zip(params,param_names):
                if p is not None:
                    params_valid.append(p)
                else:
                    raise ValueError('No interaction parameter specified for '+pname)
            self.interaction_parameters = params_valid

        epsilon = self.thermodynamics.adsorbate_interactions.params_to_matrix(E_f+self.interaction_parameters)
        epsilon = list(epsilon.ravel())
        return E_f + epsilon


class MultiSurfaceThermodynamicScaler(ThermodynamicScaler):
    """ThermodynamicScaler for several surfaces in one model, in one of two
    ways:

    - With 'surface' as one of the two descriptors, e.g.
      descriptor_names = ['surface', 'voltage'], the surface is a map axis
      running over the indices 0 .. N-1 of surface_names. Its range and
      resolution are set automatically when the model runs, so whatever
      descriptor_ranges and resolution give for it is replaced.
    - Without a 'surface' descriptor, e.g.
      descriptor_names = ['voltage', 'temperature'], ReactionModel.run maps
      the two descriptors once for each surface. The maps of all surfaces
      are collected in surface_maps; select_surface(name) puts one
      surface's maps into the usual coverage_map, rate_map, ... attributes.

    At each point the energies of the current surface are used: formation
    energies, per-surface thermodynamic parameters (gc_params,
    gc_reference_potential) and adsorbate interaction parameters. The
    surface index is available to other parts of the model as
    surface_index.

    Vibrational frequencies are stored once per species, not per surface,
    so all surfaces share them."""

    surface_descriptor = 'surface'

    def maps_per_surface(self):
        """True when ReactionModel.run should map the descriptors once for
        each surface (no 'surface' descriptor)."""
        return self.surface_descriptor not in list(self.descriptor_names or [])

    def prepare_descriptor_space(self):
        """Set the range and resolution of the surface axis (if 'surface'
        is a descriptor) and make the thermodynamic corrections depend on
        the surface. Called by ReactionModel.run before mapping."""
        if len(self.surface_names or []) < 1:
            raise ValueError('No surface_names given.')
        if 'surface_index' not in self.thermodynamic_variables:
            self.thermodynamic_variables.append('surface_index')
        if self.maps_per_surface():
            return
        names = list(self.descriptor_names)
        i = names.index(self.surface_descriptor)
        n = len(self.surface_names)
        if getattr(self, 'descriptor_ranges', None):
            ranges = [list(r) if r is not None else None
                      for r in self.descriptor_ranges]
            if ranges[i] is not None and \
                    [float(v) for v in ranges[i]] != [0., float(n - 1)]:
                print('Info: surface descriptor range set to [0, ' +
                      str(n - 1) + '] (one point per surface).')
            ranges[i] = [0, n - 1]
            self.descriptor_ranges = ranges
        if getattr(self, 'resolution', None) is not None:
            resolution = list(self.resolution)
            if resolution[i] != n:
                print('Info: surface descriptor resolution set to ' + str(n) +
                      ' (one point per surface).')
            resolution[i] = n
            self.resolution = resolution

    def _set_surface(self, descriptors):
        """Set surface_index from the surface descriptor of a point, or,
        without a 'surface' descriptor, check the one set by
        ReactionModel.run for the surface being mapped."""
        names = list(self.descriptor_names)
        if self.surface_descriptor not in names:
            index = self.surface_index
            if index is None:
                raise ValueError(
                    'No surface selected: without a \'surface\' descriptor, '
                    'ReactionModel.run maps each surface in turn (or set '
                    'surface_index).')
            index = int(index)
            if not 0 <= index < len(self.surface_names):
                raise ValueError('surface_index ' + str(index) + ' is not the '
                                 'index of one of the surfaces ' +
                                 str(list(self.surface_names)) + '.')
            return index
        value = float(descriptors[names.index(self.surface_descriptor)])
        index = int(round(value))
        if abs(value - index) > 1e-6 or not 0 <= index < len(self.surface_names):
            raise ValueError(
                'Surface descriptor value ' + str(value) + ' is not the index '
                'of one of the surfaces ' + str(list(self.surface_names)) + '.')
        self.surface_index = index
        return index

    def get_electronic_energies(self, descriptors):
        index = self._set_surface(descriptors)

        if self.adsorbate_interaction_model not in [None, 'ideal']:
            if not getattr(self.thermodynamics.adsorbate_interactions,
                           '_parameterized', None):
                self.thermodynamics.adsorbate_interactions.parameterize_interactions()

        energy_dict = {}
        surface = self.surface_names[index]
        for species in self.adsorbate_names + self.transition_state_names:
            energies = self.species_definitions[species]['formation_energy']
            E = energies[index] if isinstance(energies, (list, tuple)) else energies
            if E is None:
                raise ValueError('No formation energy for ' + species +
                                 ' on surface ' + surface + '. Check input file.')
            energy_dict[species] = E
        for species in self.gas_names + self.site_names:
            energy_dict[species] = self.species_definitions[species]['formation_energy']
        return energy_dict

    def _thermodynamic_descriptors(self, descriptors):
        """All descriptors except 'surface'."""
        self._set_surface(descriptors)
        names = list(self.descriptor_names)
        if self.surface_descriptor not in names:
            return names, list(descriptors)
        i = names.index(self.surface_descriptor)
        values = list(descriptors)
        return names[:i] + names[i + 1:], values[:i] + values[i + 1:]

    def get_formation_energy_interaction_parameters(self, descriptors):
        E_f = self.get_formation_energy_parameters(descriptors)
        index = self.surface_index
        if self.interaction_cross_term_names:
            param_names = self.adsorbate_names + self.interaction_cross_term_names
        else:
            param_names = self.adsorbate_names

        if self.interaction_parameters:
            # given directly: the same for every surface
            params = list(self.interaction_parameters)
        else:
            cache = getattr(self, '_surface_interaction_parameters', None)
            if cache is None:
                cache = {}
                self._surface_interaction_parameters = cache
            if index not in cache:
                info = self.thermodynamics.adsorbate_interactions.get_interaction_info()
                params = []
                for pname in param_names:
                    p = info[pname]
                    p = p[index] if isinstance(p, (list, tuple)) else p
                    if p is None:
                        raise ValueError(
                            'No interaction parameter specified for ' + pname +
                            ' on surface ' + self.surface_names[index])
                    params.append(p)
                cache[index] = params
            params = cache[index]

        epsilon = self.thermodynamics.adsorbate_interactions.params_to_matrix(E_f + params)
        epsilon = list(epsilon.ravel())
        return E_f + epsilon
