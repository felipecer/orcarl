from orca_rl.simulator.models.observer import SimulationObserver
from orca_rl.simulator.models.messages import (
    BaseMessage,
    AgentPositionsUpdateMessage,
    ObstaclesProcessedMessage,
    GoalsProcessedMessage,
    GoalPositionUpdatedMessage,
    NewObstacleAddedMessage,
    SimulationInitializedMessage
)


class TextRenderer(SimulationObserver):
    def __init__(self):
        self.active = True

    def setup(self):
        """Initial setup for the renderer (optional for text-based rendering)."""
        print("TextRenderer setup complete.")

    def is_active(self):
        """Check if the renderer is still active. Always True for simplicity."""
        return self.active

    def stop(self):
        """Method to stop the rendering loop."""
        self.active = False

    def update(self, message: BaseMessage):
        if isinstance(message, SimulationInitializedMessage):
            print(f"Simulation Initialized: {message.message}")
            if message.agent_initialization_data:
                for agent in message.agent_initialization_data:
                    behaviour = agent.get('behaviour', 'default')
                    print(f"Agent {agent['agent_id']}: Radius={agent['radius']}, MaxSpeed={agent['max_speed']}, "
                          f"NeighborDist={agent['neighbor_dist']}, MaxNeighbors={agent['max_neighbors']}, "
                          f"TimeHorizon={agent['time_horizon']}, TimeHorizonObst={agent['time_horizon_obst']}, "
                          f"Goal={agent['goal']}, Behaviour={behaviour}")

        elif isinstance(message, ObstaclesProcessedMessage):
            print(f"Obstacles Processed: {len(message.obstacles)} obstacles")
            for i, obstacle in enumerate(message.obstacles):
                print(f"Obstacle {i}: {obstacle}")

        elif isinstance(message, GoalsProcessedMessage):
            print(f"Goals Processed: {len(message.goals)} goals")
            for agent_id, goal in message.goals.items():
                print(f"Agent {agent_id} goal at position {goal}")

        elif isinstance(message, AgentPositionsUpdateMessage):
            for agent_data in message.agent_positions:
                agent_id = agent_data[0]
                x, y = agent_data[1], agent_data[2]
                if len(agent_data) > 3:
                    velocity = agent_data[3]
                    pref_velocity = agent_data[4]
                    distance_to_goal = agent_data[5] if len(
                        agent_data) > 5 else None
                    print(f"Step {message.step}: Agent {agent_id} at position ({x}, {y}), velocity ({velocity}), preferred velocity ({pref_velocity}), distance to goal: {distance_to_goal}")
                else:
                    print(
                        f"Step {message.step}: Agent {agent_id} at position ({x}, {y})")

        elif isinstance(message, GoalPositionUpdatedMessage):
            print(
                f"Goal {message.goal_id} updated to new position {message.new_position}")

        elif isinstance(message, NewObstacleAddedMessage):
            print(f"New Obstacle Added: {message.obstacle}")
