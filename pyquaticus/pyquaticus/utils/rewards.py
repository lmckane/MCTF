# DISTRIBUTION STATEMENT A. Approved for public release. Distribution is unlimited.
#
# This material is based upon work supported by the Under Secretary of Defense for
# Research and Engineering under Air Force Contract No. FA8702-15-D-0001. Any opinions,
# findings, conclusions or recommendations expressed in this material are those of the
# author(s) and do not necessarily reflect the views of the Under Secretary of Defense
# for Research and Engineering.
#
# (C) 2023 Massachusetts Institute of Technology.
#
# The software/firmware is provided to you on an As-Is basis
#
# Delivered to the U.S. Government with Unlimited Rights, as defined in DFARS
# Part 252.227-7013 or 7014 (Feb 2014). Notwithstanding any copyright notice, U.S.
# Government rights in this work are defined by DFARS 252.227-7013 or DFARS
# 252.227-7014 as detailed above. Use of this work other than as specifically
# authorized by the U.S. Government may violate any copyrights that exist in this
# work.

# SPDX-License-Identifier: BSD-3-Clause

"""
#Configureable Rewards
    # -- NOTE --
    #   All headings are in nautical format
    #                 0
    #                 |
    #          270 -- . -- 90
    #                 |
    #                180
    #
    # This can be converted the standard heading format that is counterclockwise
    # by using the heading_angle_conversion(deg) function found in utils.py
    #
    #
    ## Each custom reward function should have the following arguments ##
    Args:
        agent_id (int): ID of the agent we are computing the reward for
        team (Team): team of the agent we are computing the reward for
        agents (list): list of agent ID's (this is used to map agent_id's to agent indices and viceversa)
        agent_inds_of_team (dict): mapping from team to agent indices of that team
        state (dict):
            'agent_position' (array): list of agent positions (indexed in the order of agents list)

                        Ex. Usage: Get agent's current position
                        agent_id = 'agent_1'
                        position = state['agent_position'][agents.index(agent_id)]

            'prev_agent_position' (array): list of agent positions (indexed in the order of agents list) at the previous timestep

                        Ex. Usage: Get agent's previous position
                        agent_id = 'agent_1'
                        prev_position = state['prev_agent_position'][agents.index(agent_id)]

            'agent_speed' (array): list of agent speeds (indexed in the order of agents list)

                        Ex. Usage: Get agent's speed
                        agent_id = 'agent_1'
                        speed = state

            'agent_heading' (array): list of agent headings (indexed in the order of agents list)

                        Ex. Usage: Get agent's heading
                        agent_id = 'agent_1'
                        heading = state['agent_heading'][agents.index(agent_id)]

            'agent_on_sides' (array): list of booleans (indexed in the order of agents list) where True means the
                                      agent is on its own side, and False means the agent is not on its own side

                        Ex. Usage: Check if agent is on its own side
                        agent_id = 'agent_1'
                        on_own_side = state['agent_on_sides'][agents.index(agent_id)]

            'agent_oob' (array): list of booleans (indexed in the order of agents list) where True means the
                                 agent is out-of-bounds (OOB), and False means the agent is not out-of-bounds
                        
                        Ex. Usage: Check if agent is out-of-bounds
                        agent_id = 'agent_1'
                        num_oob = state['agent_oob'][agents.index(agent_id)]
            
            'agent_has_flag' (array): list of booleans (indexed in the order of agents list) where True means the
                                     agent has a flag, and False means the agent does not have a flag

                        Ex. Usage: Check if agent has a flag
                        agent_id = 'agent_1'
                        has_flag = state['agent_has_flag'][agents.index(agent_id)]

            'agent_is_tagged' (array): list of booleans (indexed in the order of agents list) where True means
                                       the agent is tagged, and False means the agent is not tagged

                        Ex. Usage: Check if agent is tagged
                        agent_id = 'agent_1'
                        is_tagged = state['agent_is_tagged'][agents.index(agent_id)]

            'agent_made_tag' (array): list (indexed in the order of agents list) where the value at an entry is the index of a different
                                     agent which the agent at the given index has tagged at the current timestep, otherwise None

                        Ex. Usage: Check if agent has tagged an agent
                        agent_id = 'agent_1'
                        tagged_opponent_idx = state['agent_made_tag'][agents.index(agent_id)]

            'agent_tagging_cooldown' (array): current agent tagging cooldowns (indexed in the order of agents list)
                        Note: agent is able to tag when this value is equal to tagging_cooldown
    
                        Ex. Usage: Get agent's current tagging cooldown
                        agent_id = 'agent_1'
                        cooldown = self.state['agent_tagging_cooldown'][agents.index(agent_id)]

            'dist_bearing_to_obstacles' (dict): For each agent in game list out distances and bearings
                                                to all obstacles in game in order of obstacles list

            'flag_home' (array): list of flag homes (indexed by team number)

            'flag_position' (array): list of flag homes (indexed by team number)

            'flag_taken' (array): list of booleans (indexed by team number) where True means the team's flag
                                  is taken (picked up by an opponent), and False means the flag is not taken 

            'team_has_flag' (array): list of booleans (indexed by team number) where True means an agent of the
                                     team has a flag, and False means that no agents are in possesion of a flag

            'captures' (array): list of total captures made by each team (indexed by team number)

            'tags' (array): list of total tags made by each team (indexed by team number)

            'grabs' (array): list of total flag grabs made by each team (indexed by team number)

            'agent_collisions' (array): list of total agent collisions  for each agent (indexed in the order of agents list)

            'agent_dynamics' (array): list of dictionaries containing agent-specific dynamics information (state attribute of a dynamics class - see dynamics.py)

            ######################################################################################
            ##### The following keys will exist in the state dictionary if lidar_obs is True #####
                'lidar_labels' (dict):

                'lidar_labels' (dict):

                'lidar_labels' (dict):
            ######################################################################################
            
            'obs_hist_buffer' (dict): Observation history buffer where the keys are agent_id's and values are the agents' observations

            'global_state_hist_buffer' (array): Global state history buffer

        prev_state (dict): Contains the state information from the previous step

        env_size (array): field dimensions [horizontal, vertical]

        agent_radii (array): list of agent radii (indexed in the order of agents list)

        catch_radius (float): tag and flag grab radius

        scrimmage_coords (array): endpoints [x,y] of the scrimmage line

        max_speeds (list): list of agent max speeds (indexed in the order of agents list)

        tagging_cooldown (float): tagging cooldown time
"""

import math
import numpy

from pyquaticus.structs import Team
from pyquaticus.utils.utils import *

### Example Reward Funtion ###
def example_reward(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    return 0.0

def caps_and_grabs(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    reward = 0.0
    prev_num_oob = prev_state['agent_oob'][agents.index(agent_id)]
    num_oob = state['agent_oob'][agents.index(agent_id)]
    if num_oob > prev_num_oob:
        reward += -1.0

    #Check if agents lost flag
    prev_has_flag = prev_state['agent_has_flag'][agents.index(agent_id)]
    has_flag = state['agent_has_flag'][agents.index(agent_id)]
    #Agent lost flag
    if (prev_has_flag > has_flag): 
        reward += -0.25
    
    #Grabs and captures are of shape [team_0 (BLUE), team_1 (RED)] the value at the index 0 corresponds to the number of grabs
    for t in range(len(state['grabs'])):
        prev_num_grabs = prev_state['grabs'][t]
        num_grabs = state['grabs'][t]
        if num_grabs > prev_num_grabs:
            reward += 0.25 if t == int(team) else -0.25

        prev_num_caps = prev_state['captures'][t]
        num_caps = state['captures'][t]
        if num_caps > prev_num_caps:
            reward += 1.0 if t == int(team) else -1.0

    return reward

### Add Custom Reward Functions Here ###
def mctf_individual_shaping(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    """
    Sparse individual shaping:
      - Stronger OOB entry and dwell penalties.
      - Pickup bonus.
      - Tag shaping (tag success reward, tagged penalty).
      - Extra penalty for non-capture flag loss.
      - Capture bonus gated to carrier transition.
    """
    idx = agents.index(agent_id)
    team_idx = int(team)

    reward = -0.001

    prev_oob = bool(prev_state["agent_oob"][idx])
    oob = bool(state["agent_oob"][idx])
    if oob and not prev_oob:
        reward -= 1.1
    if oob:
        reward -= 0.02
    if prev_oob and not oob:
        reward += 0.015

    prev_has_flag = bool(prev_state["agent_has_flag"][idx])
    has_flag = bool(state["agent_has_flag"][idx])
    if has_flag and not prev_has_flag:
        reward += 1.25

    # Light tag shaping:
    # - small positive reward for successfully tagging an opponent
    # - small penalty for getting tagged, stronger if tagged while carrying flag
    tagged_opp_idx = state["agent_made_tag"][idx]
    if tagged_opp_idx is not None:
        reward += 0.08
        if bool(prev_state["agent_has_flag"][tagged_opp_idx]):
            reward += 0.12
    prev_tagged = bool(prev_state["agent_is_tagged"][idx])
    cur_tagged = bool(state["agent_is_tagged"][idx])
    if cur_tagged and not prev_tagged:
        reward -= 0.12
        if prev_has_flag:
            reward -= 0.18

    prev_caps = int(prev_state["captures"][team_idx])
    caps = int(state["captures"][team_idx])
    if prev_has_flag and not has_flag and caps <= prev_caps:
        reward -= 0.3
    if caps > prev_caps and prev_has_flag and not has_flag:
        reward += 3.5

    return reward


def mctf_individual_shaping_carry(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    """
    Sparse shaping + light carry-home guidance.
    """
    idx = agents.index(agent_id)
    team_idx = int(team)

    reward = -0.001

    prev_oob = bool(prev_state["agent_oob"][idx])
    oob = bool(state["agent_oob"][idx])
    prev_has_flag = bool(prev_state["agent_has_flag"][idx])
    has_flag = bool(state["agent_has_flag"][idx])

    if oob and not prev_oob:
        reward -= 0.9
    if oob:
        reward -= 0.01

    if has_flag and not prev_has_flag:
        reward += 1.25

    if has_flag and not oob:
        cur_pos = numpy.asarray(state["agent_position"][idx], dtype=float)
        prev_pos = numpy.asarray(prev_state["agent_position"][idx], dtype=float)
        own_home_cur = numpy.asarray(state["flag_home"][team_idx], dtype=float)
        own_home_prev = numpy.asarray(prev_state["flag_home"][team_idx], dtype=float)
        prev_dist_to_home = numpy.linalg.norm(prev_pos - own_home_prev)
        cur_dist_to_home = numpy.linalg.norm(cur_pos - own_home_cur)
        reward += 0.04 * (prev_dist_to_home - cur_dist_to_home)
        reward += 0.002

    prev_caps = int(prev_state["captures"][team_idx])
    caps = int(state["captures"][team_idx])
    if caps > prev_caps and prev_has_flag and not has_flag:
        reward += 3.0

    return reward


def mctf_individual_shaping_carry_drop(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    """
    Carry shaping + drop penalty.
    """
    idx = agents.index(agent_id)
    team_idx = int(team)

    reward = -0.001

    prev_oob = bool(prev_state["agent_oob"][idx])
    oob = bool(state["agent_oob"][idx])
    prev_has_flag = bool(prev_state["agent_has_flag"][idx])
    has_flag = bool(state["agent_has_flag"][idx])

    if oob and not prev_oob:
        reward -= 0.9
    if oob:
        reward -= 0.01

    if has_flag and not prev_has_flag:
        reward += 1.25
    if prev_has_flag and not has_flag:
        reward -= 0.35

    if has_flag and not oob:
        cur_pos = numpy.asarray(state["agent_position"][idx], dtype=float)
        prev_pos = numpy.asarray(prev_state["agent_position"][idx], dtype=float)
        own_home_cur = numpy.asarray(state["flag_home"][team_idx], dtype=float)
        own_home_prev = numpy.asarray(prev_state["flag_home"][team_idx], dtype=float)
        prev_dist_to_home = numpy.linalg.norm(prev_pos - own_home_prev)
        cur_dist_to_home = numpy.linalg.norm(cur_pos - own_home_cur)
        reward += 0.04 * (prev_dist_to_home - cur_dist_to_home)
        reward += 0.002

    prev_caps = int(prev_state["captures"][team_idx])
    caps = int(state["captures"][team_idx])
    if caps > prev_caps and prev_has_flag and not has_flag:
        reward += 3.0

    return reward


def mctf_individual_shaping_oob_strict(
    agent_id: str,
    team: Team,
    agents: list,
    agent_inds_of_team: dict,
    state: dict,
    prev_state: dict,
    env_size: np.ndarray,
    agent_radius: np.ndarray,
    catch_radius: float,
    scrimmage_coords: np.ndarray,
    max_speeds: list,
    tagging_cooldown: float
):
    """
    OOB-priority shaping:
      - Strongly discourages any OOB behavior.
      - Keeps sparse pickup/capture incentives.
    """
    idx = agents.index(agent_id)
    team_idx = int(team)

    reward = -0.001

    prev_oob = bool(prev_state["agent_oob"][idx])
    oob = bool(state["agent_oob"][idx])
    prev_has_flag = bool(prev_state["agent_has_flag"][idx])
    has_flag = bool(state["agent_has_flag"][idx])

    if oob and not prev_oob:
        reward -= 1.20
    if oob:
        reward -= 0.02
        if has_flag:
            reward -= 0.01

    if has_flag and not prev_has_flag:
        reward += 1.25

    prev_caps = int(prev_state["captures"][team_idx])
    caps = int(state["captures"][team_idx])
    if caps > prev_caps and prev_has_flag and not has_flag:
        reward += 3.0

    return reward
