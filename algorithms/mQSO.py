import numpy as np

class ObjectiveFunction():
    def __init__(self, function, bounds: tuple[int,int], dimension: int):
        self.f = function
        self.bounds = bounds
        self.dim = dimension
    
    def random_vector_uniform(self):
        return np.array([np.random.uniform(low=self.bounds[0], high=self.bounds[1]) for _ in range(self.dim)])

    def __call__(self, vector):
        return self.f(vector)
    
    def __str__(self):
        return f"Objective function with bounds {self.bounds} and dimension {self.dim}"
    

class Particle(object):
    def __init__(self, objective_function: ObjectiveFunction):
        self.f = objective_function
        self.position = self.f.random_vector_uniform()
        # TODO: Particle Swarm Optimization: Velocity Initialization by Andries Engel
        self.attractor = {'position': self.position, 'value': self.f(self.position)}
        self.velocity = np.array([np.random.uniform(-0.1, 0.1) for _ in range(objective_function.dim)])

    def _reinitialize(self):
        self.position = self.f.random_vector_uniform()
        self.velocity = np.array([np.random.uniform(-0.1, 0.1) for _ in range(self.f.dim)])
        self.attractor = {'position': self.position, 'value': self.f(self.position)}

    def _update_best_position(self):
        value = self.f(self.position)
        if value < self.attractor['value']: # seems unnecessary to recalculate the value here
            self.attractor = {'position': self.position, 'value': value}
            return True
        return False

    def _update_velocity(self, swarm_best_position: np.array, multiplier: float = 1.0):
        # see "Comparing inertia weights and constriction factors in particle swarm optimization"
        # and "Multi-swarm Optimization in Dynamic Environments"
        c1 = 2.05
        c2 = 2.05
        constriction = 0.729844
        self.velocity = constriction * (self.velocity + c1 * np.random.rand(self.f.dim) * (swarm_best_position - self.position) + c2 * np.random.rand(self.f.dim) * (self.attractor['position'] - self.position))
        # self.velocity = constriction * np.random.rand(self.f.dim) * (swarm_best_position - self.position)
        return self.velocity * multiplier 

    def _update_position(self):
        self.position = self.position + self.velocity
        return self.position


    def iterate(self, swarm_best_position: np.array, velocity_multiplier: float = 1.0):
        self._update_velocity(swarm_best_position, velocity_multiplier)
        self._update_position()
        self._update_best_position()
        
    
class NeutralParticle(Particle):
    pass
        

class QuantumParticle(Particle):
    def __init__(self, objective_function: ObjectiveFunction, cloud_radius: float):
        super().__init__(objective_function)
        self.cloud_radius = cloud_radius

    def _update_position(self, swarm_best_position: np.array):
        # scale random vector to cloud radius
        self.position = swarm_best_position + np.random.rand(self.f.dim) * 2*self.cloud_radius - self.cloud_radius
        return self.position

    def iterate(self, swarm_best_position: np.array, velocity_multiplier: float = 1.0):
        self._update_position(swarm_best_position)
        self._update_best_position()


class Swarm(object):
    def __init__(self, n_particles: tuple[int,int], objective_function: ObjectiveFunction, convergence_radius: float, cloud_radius: float):
        self.n_particles = n_particles
        self.particles = []
        self.f = objective_function
        self.convergence_radius = convergence_radius
        self.cloud_radius = cloud_radius

        self.converged = False
        self.attractor = {'position': None, 'value': np.inf}
        self.neutral_size = np.inf
        self.reinit = False

        self._initialize_particles()
        self._update_best_position()
        self._update_neutral_size()

    def _reinitialize(self):
        for particle in self.particles:
            particle._reinitialize()
        self.attractor = {'position': None, 'value': np.inf}

        self._update_best_position()
        self._update_neutral_size()

    def _initialize_particles(self):
        for _ in range(self.n_particles[0]):
            self.particles.append(NeutralParticle(self.f))
        for _ in range(self.n_particles[1]):
            self.particles.append(QuantumParticle(self.f, self.cloud_radius))

    def _update_best_position(self):
        for particle in self.particles:
            if particle.attractor['value'] < self.attractor['value']:
                self.attractor['position'] = particle.attractor['position']
                self.attractor['value'] = particle.attractor['value']

    def _update_neutral_size(self):
        if self.convergence_radius == 0:
            return  # no convergence radius, so no need to calculate neutral size
        
        # largest component separation between any two neutral particles
        self.neutral_size = 0
        for k in range(self.n_particles[0]):
            for l in range(k+1, self.n_particles[0]):
                for j in range(self.f.dim):
                    self.neutral_size = max(self.neutral_size, abs(self.particles[k].position[j] - self.particles[l].position[j]))

        if self.neutral_size < self.convergence_radius:
            self.converged = True
        else:
            self.converged = False
            
    def reset_after_drift(self, obj_func: ObjectiveFunction):
        self.converged = False
        for particle in self.particles:
            particle.f = obj_func  # Update objective function for all particles
            particle.attractor['value'] =  np.inf
        
        self.f = obj_func  # Update objective function for the swarm
        self.attractor['value'] =  np.inf

    def iterate(self, velocity_multiplier: float = 1.0):
        if self.reinit:
            self._reinitialize()
            self.reinit = False
        else:
            for particle in self.particles:
                particle.iterate(self.attractor['position'], velocity_multiplier)
            self._update_best_position()
            self._update_neutral_size()


class MQSO(object): # minimization problem
    def __init__(self, n_swarms: int, n_particles_per_swarm: tuple[int,int,int], 
                 objective_function: ObjectiveFunction, exclusion_radius: float = None, 
                 convergence_radius: float = None, cloud_radius: float = None):
        self.n_swarms = n_swarms
        self.n_particles_per_swarm = n_particles_per_swarm
        self.objective_function = objective_function

        self.exclusion_radius = exclusion_radius
        if exclusion_radius is None:
            self.exclusion_radius = self.calculate_exclusion_radius()

        self.convergence_radius = convergence_radius
        if convergence_radius is None:
            self.convergence_radius = self.exclusion_radius

        self.cloud_radius = cloud_radius
        # if cloud_radius is None:
        #     if n_particles_per_swarm[1] > 0: # qpso
        #         self.cloud_radius = 1
        #     elif n_particles_per_swarm[2] > 0: # cpso
        #         self.cloud_radius = 0.1
            
        self.swarms = []
        self._initialize_swarms()
        
    def _initialize_swarms(self):
        for _ in range(self.n_swarms):
            self.swarms.append(Swarm(
                self.n_particles_per_swarm, 
                self.objective_function, 
                self.convergence_radius,
                self.cloud_radius, 
            ))

    def _set_reinitialize_worst_swarm(self):
        worst_swarm_index = np.argmax([swarm.attractor['value'] for swarm in self.swarms])
        self.swarms[worst_swarm_index].reinit = True
        return worst_swarm_index

    def _apply_exclusion(self, i, j):
        if np.linalg.norm(self.swarms[i].attractor['position'] - self.swarms[j].attractor['position']) < self.exclusion_radius:
            if self.swarms[i].attractor['value'] < self.swarms[j].attractor['value']:
                self.swarms[j].reinit = True
            else:
                self.swarms[i].reinit = True
            return True
        return False

    def calculate_exclusion_radius(self, n_peaks = None):
        if n_peaks is None:
            n_peaks = self.n_swarms
        return 0.5*((self.objective_function.bounds[1]-self.objective_function.bounds[0])/(n_peaks**(1/self.objective_function.dim)))

    def has_converged(self):
        for swarm in self.swarms:
            if not swarm.converged:
                return False
        return True
        

    def iterate(self):
        # anti-convergence
        if self.has_converged():
            self._set_reinitialize_worst_swarm()

        # exclusion 
        # what if I initialise one that now ends up being close to another one?
        for i in range(self.n_swarms):
            for j in range(i+1, self.n_swarms):
                self._apply_exclusion(i, j)

        for swarm in self.swarms:
            swarm.iterate()
        