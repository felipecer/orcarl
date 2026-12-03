from orca_rl.simulator.models.agent import AgentDefaults, GoalGroup
from orca_rl.simulator.models.simulation_configuration.registry import global_registry

from pydantic import BaseModel, model_validator, Field

from typing import Any, List, Optional


class AgentGroup(BaseModel):
    behaviour: Optional[str] = None
    agent_defaults: Optional[AgentDefaults] = None
    pattern: Any
    goals: Optional[GoalGroup] = None
    assigned_behaviors: List[str] = Field(default_factory=list)

    @model_validator(mode='before')
    def resolve_behaviour_or_defaults(cls, values):
        pattern_obj = values.get('pattern')
        agent_count = getattr(pattern_obj, 'count', 0)

        behaviour_name = values.get('behaviour')
        agent_defaults = values.get('agent_defaults')

        if behaviour_name and agent_defaults:
            raise ValueError(
                "Specify either 'behaviour' or 'agent_defaults', not both.")

        if behaviour_name:
            behaviour_instance = global_registry.get('behaviour', behaviour_name)
            if not behaviour_instance:
                raise ValueError(f"Behaviour '{behaviour_name}' not found in registry.")
            agent_defaults = behaviour_instance.get_agent_params()
            values['agent_defaults'] = agent_defaults

            from orca_rl.simulator.models.behaviours.ORCA.orca import EitherBehaviour
            if isinstance(behaviour_instance, EitherBehaviour):
                assigned = []
                for _ in range(agent_count):
                    chosen = behaviour_instance._select_next_behavior()
                    assigned.append(chosen)
                values['assigned_behaviors'] = assigned
            else:
                values['assigned_behaviors'] = [behaviour_name] * agent_count

        if not agent_defaults and not behaviour_name:
            values['agent_defaults'] = values.get('global_agent_defaults')
        return values
