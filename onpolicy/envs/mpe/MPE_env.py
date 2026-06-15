from .environment import MultiAgentEnv, MultiAgentEnv_tag
from .environment_local import MultiAgentEnv_local, MultiAgentEnv_teamid
from .environment_local_teamid import MultiAgentEnv_local_teamid
from .environment_local_hetero import MultiAgentEnv_local_hetero, MultiAgentEnv_local_hetero_tag, MultiAgentEnv_local_hetero_tag_occlusion
from .scenarios import load


def MPEEnv(args):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    if args.scenario_name == 'simple_tag':
        env = MultiAgentEnv_tag(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info, discrete_action=False)
    else:
        env = MultiAgentEnv(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info, discrete_action=False)
    

    return env

def MPEEnv_local(args):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    env = MultiAgentEnv_local(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info, discrete_action=False)

    return env

def MPEEnv_local_teamid(args):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    env = MultiAgentEnv_local_teamid(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info, discrete_action=False)

    return env

def MPEEnv_teamid(args):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    env = MultiAgentEnv_teamid(world, scenario.reset_world,
                        scenario.reward, scenario.observation, scenario.info, discrete_action=False)

    return env

def MPEEnv_local_hetero(args):
    '''
    Creates a MultiAgentEnv object as env. This can be used similar to a gym
    environment by calling env.reset() and env.step().
    Use env.render() to view the environment on the screen.

    Input:
        scenario_name   :   name of the scenario from ./scenarios/ to be Returns
                            (without the .py extension)
        benchmark       :   whether you want to produce benchmarking data
                            (usually only done during evaluation)

    Some useful env properties (see environment.py):
        .observation_space  :   Returns the observation space for each agent
        .action_space       :   Returns the action space for each agent
        .n                  :   Returns the number of Agents
    '''

    # load scenario from script
    scenario = load(args.scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world(args)
    # create multiagent environment
    if args.scenario_name == 'simple_spread':
        env = MultiAgentEnv_local_hetero(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.info, discrete_action=False)
    elif args.scenario_name == 'simple_tag':
        if args.occlusion:
            env = MultiAgentEnv_local_hetero_tag_occlusion(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.info, discrete_action=False)
        else:
            env = MultiAgentEnv_local_hetero_tag(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.info, discrete_action=False)
    else:
        raise NotImplementedError
    return env