from typing import List, Optional
from pydantic import BaseModel, ValidationError, model_validator
import yaml
from orca_rl.simulator.models.AgentGroup import AgentGroup
from orca_rl.simulator.models.agent import AgentDefaults
from orca_rl.simulator.models.simulation_configuration.registry import global_registry
import argparse


class MapSettings(BaseModel):
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    cell_size: int
    show_goals: Optional[str] = 'all'

    @model_validator(mode='before')
    def validate_show_goals(cls, values):
        valid_options = {'all', 'none', 'intelligent_agent'}
        show_goals_value = values.get('show_goals')
        if show_goals_value not in valid_options:
            raise ValueError(
                f"Invalid value for 'show_goals'. Must be one of {valid_options}.")
        return values


class Simulation(BaseModel):
    time_step: float
    max_steps: Optional[int] = 0
    map_settings: Optional[MapSettings] = None
    agent_defaults: AgentDefaults
    agents: List[AgentGroup]
    obstacles: Optional[List] = None
    dynamics: Optional[List] = None
    intelligent_agent_id: Optional[int] = 0

    @staticmethod
    def validate_entities(category: str, entities_data: List[dict]):
        """Validate and instantiate entities using the global registry."""
        validated_entities = []
        for entity in entities_data:
            entity_type = entity.get('name')
            if entity_type is None:
                raise ValueError(f"Each {category} must have a 'name' field.")
            validated_entity = global_registry.instantiate(
                category=category, **entity)
            validated_entities.append(validated_entity)
        return validated_entities

    @model_validator(mode='before')
    def validate_dynamics(cls, values):
        dynamic_data = values.get('dynamics', [])
        values['dynamics'] = cls.validate_entities(
            category='dynamic', entities_data=dynamic_data)
        return values

    @model_validator(mode='before')
    def validate_obstacles(cls, values):
        obstacle_data = values.get('obstacles', [])
        values['obstacles'] = cls.validate_entities(
            category='shape', entities_data=obstacle_data)
        return values

    @model_validator(mode='before')
    def validate_events(cls, values):
        events_data = values.get('events', [])
        validated_events = []

        for event in events_data:
            event_type = event.get('name')
            if event_type is None:
                raise ValueError("Each event must have a 'name' field.")

            event_instance = global_registry.instantiate(
                category='event', **event)
            validated_events.append(event_instance)

        values['events'] = validated_events
        return values

    @model_validator(mode='before')
    def validate_agents(cls, values):
        agents_data = values.get('agents', [])
        validated_agents = []

        for agent in agents_data:
            pattern_data = agent.get('pattern')
            if pattern_data is None or 'name' not in pattern_data:
                raise ValueError(
                    "Each agent pattern must have a 'name' field.")

            pattern_instance = global_registry.instantiate(
                category='distribution_pattern', **pattern_data)
            agent['pattern'] = pattern_instance

            if agent.get('goals'):
                goal_data = agent['goals']
                goal_pattern_data = goal_data.get('pattern')
                if goal_pattern_data is None or 'name' not in goal_pattern_data:
                    raise ValueError(
                        "Each goal pattern must have a 'name' field.")

                goal_pattern_instance = global_registry.instantiate(
                    category='distribution_pattern', **goal_pattern_data)
                agent['goals']['pattern'] = goal_pattern_instance

            validated_agents.append(agent)

        values['agents'] = validated_agents
        return values

    class Config:
        arbitrary_types_allowed = True
