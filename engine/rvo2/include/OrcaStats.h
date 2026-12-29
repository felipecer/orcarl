#ifndef RVO_ORCA_STATS_H_
#define RVO_ORCA_STATS_H_

#include <cstddef>

namespace RVO
{
	/**
	 * \brief      Per-agent diagnostics of one ORCA velocity computation.
	 *
	 * Filled by the overloads Agent::computeNewVelocity(OrcaAgentStepStats &)
	 * and RVOSimulator::doStep(std::vector<OrcaAgentStepStats> &). The
	 * original, argument-less functions are unchanged; the overloads call
	 * them and then inspect the ORCA lines they left in the agent.
	 *
	 * lp2Infeasible is true when the 2-D linear program of van den Berg et al.
	 * (2011, Sec. 5.1) has no solution, i.e. no velocity satisfies every ORCA
	 * half-plane, and RVO2 falls back to the 3-D program that returns the
	 * velocity of least violation ("safest possible", Sec. 5.3). In that case
	 * the velocity executed is not guaranteed collision-free over the horizon.
	 */
	struct OrcaAgentStepStats
	{
		bool lp2Infeasible = false;        ///< 2-D LP infeasible, 3-D fallback used.
		bool infeasibleOnObstacle = false; ///< The failing line is an obstacle line.
		std::size_t numAgentLines = 0;     ///< ORCA lines induced by agent neighbors.
		std::size_t numObstacleLines = 0;  ///< ORCA lines induced by static obstacles.
	};
}

#endif /* RVO_ORCA_STATS_H_ */
