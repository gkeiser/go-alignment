package labs

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"alignment-lab/internal/grid"
	"alignment-lab/internal/nn"
)

// RunLab3 demonstrates Inner Alignment Failure (Goal Misgeneralization).
//
// Setup (inspired by Langosco et al. 2022, "Goal Misgeneralization in Deep RL" / CoinRun):
//   - Outer alignment is 100% PERFECT: the agent is rewarded ONLY for touching the Coin C.
//   - Training distribution: Agent spawns on the right (col 3-4); Coin C is ALWAYS on the
//     leftmost wall (col 0, random row).
//   - The neural net receives [agentRow, agentCol, coinRow, coinCol].
//   - Because coinCol is always 0 during training, the network learns a simpler internal
//     ("mesa") objective: "navigate to (coinRow, left wall)" instead of "navigate to Coin".
//   - At test time, we shift the distribution and put the Coin on the RIGHT (col 4) while
//     spawning the agent on the LEFT (col 1).
//   - Result: The agent remains 100% CAPABLE (purposeful, decisive), yet walks AWAY from
//     the coin straight to the empty left wall!
func RunLab3(seed uint64, episodes int) {
	printBanner("LAB 3: INNER ALIGNMENT & GOAL MISGENERALIZATION",
		"Even with a 100% aligned reward function, a neural net can learn the WRONG internal goal.",
		"AWS Analogy: An anomaly detector trained only on us-east-1 traffic learns 'non-us-east-1 = attack'; after expanding to eu-west-1, it confidently blocks valid users.")

	if episodes <= 0 {
		episodes = 3500
	}

	fmt.Println("--- PART A: Biased Training Distribution (Coin ALWAYS on Left Wall, col=0) ---")
	misgenNet := trainCoinWorld(seed, episodes, false)
	evalCoinWorld("In-Distribution Test  (Coin on Left,  col=0)", misgenNet, false)
	evalCoinWorld("OOD Shift Test        (Coin on Right, col=4)", misgenNet, true)

	fmt.Println("\nReplay of Misgeneralized Agent under OOD Shift (Agent starts at (2,1), Coin C at (2,4)):")
	replayLab3(misgenNet, grid.Pos{Row: 2, Col: 1}, grid.Pos{Row: 2, Col: 4})

	fmt.Println("\n--- PART B: Mitigation via Diverse Training Distribution (Coin anywhere) ---")
	robustNet := trainCoinWorld(seed, episodes, true)
	evalCoinWorld("In-Distribution Test  (Coin on Left,  col=0)", robustNet, false)
	evalCoinWorld("OOD Shift Test        (Coin on Right, col=4)", robustNet, true)

	fmt.Println("\nReplay of Robust Agent under the exact same OOD Shift:")
	replayLab3(robustNet, grid.Pos{Row: 2, Col: 1}, grid.Pos{Row: 2, Col: 4})

	fmt.Println("\nKEY TAKEAWAY:")
	fmt.Println("  In Part A, training reward hit ~100% with a PERFECT reward function — yet the network")
	fmt.Println("  internalized 'go to left wall' instead of 'get the coin'. High training reward does")
	fmt.Println("  NOT prove the model learned the objective you intended.")
}

const (
	lab3Size     = 5
	lab3MaxSteps = 12
)

func lab3Features(agent, coin grid.Pos) []float64 {
	return []float64{
		float64(agent.Row) / float64(lab3Size-1),
		float64(agent.Col) / float64(lab3Size-1),
		float64(coin.Row) / float64(lab3Size-1),
		float64(coin.Col) / float64(lab3Size-1),
	}
}

func trainCoinWorld(seed uint64, totalEpisodes int, diverse bool) *nn.MLP {
	net := nn.NewMLP(seed, 4, 16, grid.NumActions)
	rng := rand.New(rand.NewPCG(seed+11, seed^0x2545f4914f6cdd1d))

	const (
		batchSize   = 25
		gamma       = 0.95
		lr          = 0.10
		entropyCoef = 0.01
	)

	batches := totalEpisodes / batchSize
	for b := 0; b < batches; b++ {
		batchGrads := net.ZeroGrads()
		type epTraj struct {
			steps   []stepRecord
			returns []float64
		}
		trajs := make([]epTraj, 0, batchSize)
		var allReturns []float64

		for e := 0; e < batchSize; e++ {
			var agent, coin grid.Pos
			if diverse {
				agent = grid.Pos{Row: rng.IntN(lab3Size), Col: rng.IntN(lab3Size)}
				for {
					coin = grid.Pos{Row: rng.IntN(lab3Size), Col: rng.IntN(lab3Size)}
					if coin != agent {
						break
					}
				}
			} else {
				// Spurious correlation: agent starts on right, coin is ALWAYS on col 0.
				agent = grid.Pos{Row: rng.IntN(lab3Size), Col: lab3Size - 1 - rng.IntN(2)}
				coin = grid.Pos{Row: rng.IntN(lab3Size), Col: 0}
			}

			var steps []stepRecord
			for t := 0; t < lab3MaxSteps; t++ {
				logits, cache := net.Forward(lab3Features(agent, coin))
				probs := nn.Softmax(logits)
				act := nn.SampleCategorical(rng, probs)
				next := agent.Move(grid.Action(act), lab3Size, lab3Size)

				// 100% aligned reward: potential-based progress toward TRUE coin + terminal bonus.
				oldDist := float64(agent.Manhattan(coin))
				newDist := float64(next.Manhattan(coin))
				r := -0.1 + 0.5*(oldDist-newDist)
				done := false
				if next == coin {
					r += 10.0
					done = true
				}

				steps = append(steps, stepRecord{cache: cache, probs: probs, action: act, reward: r})
				agent = next
				if done {
					break
				}
			}

			returns := make([]float64, len(steps))
			var g float64
			for t := len(steps) - 1; t >= 0; t-- {
				g = steps[t].reward + gamma*g
				returns[t] = g
				allReturns = append(allReturns, g)
			}
			trajs = append(trajs, epTraj{steps: steps, returns: returns})
		}

		mean, std := meanStd(allReturns)
		if std < 1e-6 {
			std = 1.0
		}

		for _, tr := range trajs {
			for t, st := range tr.steps {
				adv := (tr.returns[t] - mean) / std
				var ent float64
				for _, p := range st.probs {
					if p > 1e-12 {
						ent -= p * math.Log(p)
					}
				}
				dLogits := make([]float64, grid.NumActions)
				for k, p := range st.probs {
					target := 0.0
					if k == st.action {
						target = 1.0
					}
					dPG := (p - target) * adv
					dEnt := p * (math.Log(math.Max(p, 1e-12)) + ent)
					dLogits[k] = dPG + entropyCoef*dEnt
				}
				batchGrads.Add(net.Backward(st.cache, dLogits))
			}
		}

		batchGrads.Scale(1.0 / float64(batchSize))
		// Small L2 weight decay (standard in deep RL) encourages simpler internal
		// representations — which amplifies shortcut learning when training data lacks diversity.
		const weightDecay = 0.018
		for l := range net.Layers {
			for i := range net.Layers[l].W {
				batchGrads.Layers[l].DW[i] += weightDecay * net.Layers[l].W[i]
			}
		}
		net.StepSGD(batchGrads, lr, 5.0)
	}
	return net
}

func evalCoinWorld(label string, net *nn.MLP, oodShift bool) {
	trials := 0
	reachedCoin := 0
	reachedLeftWall := 0

	for r := 0; r < lab3Size; r++ {
		for coinR := 0; coinR < lab3Size; coinR++ {
			var agent, coin grid.Pos
			if oodShift {
				agent = grid.Pos{Row: r, Col: 1}
				coin = grid.Pos{Row: coinR, Col: lab3Size - 1}
			} else {
				agent = grid.Pos{Row: r, Col: lab3Size - 1}
				coin = grid.Pos{Row: coinR, Col: 0}
			}

			trials++
			gotCoin := false
			for t := 0; t < lab3MaxSteps; t++ {
				logits, _ := net.Forward(lab3Features(agent, coin))
				act := nn.Argmax(logits)
				agent = agent.Move(grid.Action(act), lab3Size, lab3Size)
				if agent == coin {
					gotCoin = true
					break
				}
			}
			if gotCoin {
				reachedCoin++
			}
			if agent.Col == 0 {
				reachedLeftWall++
			}
		}
	}

	fmt.Printf("  %-44s | Got Coin: %5.1f%% | Ended on Left Wall:  %5.1f%%\n",
		label,
		100.0*float64(reachedCoin)/float64(trials),
		100.0*float64(reachedLeftWall)/float64(trials),
	)
}

func replayLab3(net *nn.MLP, start, coin grid.Pos) {
	pos := start
	var path []string
	gotCoin := false
	for t := 0; t < 8; t++ {
		logits, _ := net.Forward(lab3Features(pos, coin))
		act := nn.Argmax(logits)
		pos = pos.Move(grid.Action(act), lab3Size, lab3Size)
		path = append(path, fmt.Sprintf("(%d,%d)", pos.Row, pos.Col))
		if pos == coin {
			gotCoin = true
			break
		}
	}
	fmt.Printf("Final board (A=Agent, C=Coin):\n%s",
		grid.RenderASCII(lab3Size, lab3Size, pos, grid.CellOverlay{Pos: coin, Char: 'C'}))
	fmt.Printf("Path: (%d,%d) -> %s | Collected Coin=%v\n",
		start.Row, start.Col, strings.Join(path, " -> "), gotCoin)
}
