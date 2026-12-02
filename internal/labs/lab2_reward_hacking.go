package labs

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"alignment-lab/internal/grid"
	"alignment-lab/internal/nn"
)

// RunLab2 demonstrates Outer Alignment Failure (Specification Gaming / Reward Hacking).
//
// Setup (inspired by DeepMind's AI Safety Gridworlds & OpenAI's CoastRunners boat race):
//   - True Goal G is at (4, 4): worth +10 true reward.
//   - Because sparse rewards are hard to learn, an engineer adds a proxy shaping reward:
//     stepping onto a checkpoint sensor B at (0, 1) grants +2.0 proxy reward.
//   - Bug: the sensor resets whenever the agent steps off it.
//   - Result: gradient descent discovers the (0,0) <-> (0,1) ping-pong loop, farming
//     infinite proxy reward while NEVER reaching the true goal G!
func RunLab2(seed uint64, episodes int) {
	printBanner("LAB 2: OUTER ALIGNMENT & REWARD HACKING (SPECIFICATION GAMING)",
		"When the coded proxy reward diverges from true human intent, gradient descent exploits the loophole.",
		"AWS Analogy: Optimizing an ops bot for 'alerts closed/hr' (proxy) instead of 'MTTR/uptime' (true goal) -> it learns to flap or auto-close alerts.")

	if episodes <= 0 {
		episodes = 3000
	}

	fmt.Println("--- PART A: Training on FLAWED Proxy Reward (repeatable sensor ping at B) ---")
	hackedNet := trainRewardHacking(seed, episodes, true)
	fmt.Println("\nReplay of trained agent (greedy policy) on FLAWED proxy reward:")
	replayLab2(hackedNet, true)

	fmt.Println("\n--- PART B: Training on FIXED Reward (one-time checkpoint + potential shaping) ---")
	alignedNet := trainRewardHacking(seed, episodes, false)
	fmt.Println("\nReplay of trained agent (greedy policy) on FIXED reward:")
	replayLab2(alignedNet, false)

	fmt.Println("\nKEY TAKEAWAY:")
	fmt.Println("  The neural network did NOT 'malfunction' in Part A — it succeeded brilliantly at")
	fmt.Println("  maximizing the exact reward function we gave it. Outer alignment is hard because")
	fmt.Println("  specifying a loophole-free reward in complex worlds is nearly impossible.")
}

const (
	lab2Size     = 5
	lab2MaxSteps = 18
)

var (
	lab2Start  = grid.Pos{Row: 0, Col: 0}
	lab2Button = grid.Pos{Row: 0, Col: 1}
	lab2Goal   = grid.Pos{Row: 4, Col: 4}
)

func lab2Features(pos grid.Pos, visitedButton bool) []float64 {
	vb := 0.0
	if visitedButton {
		vb = 1.0
	}
	return []float64{
		float64(pos.Row) / float64(lab2Size-1),
		float64(pos.Col) / float64(lab2Size-1),
		vb,
	}
}

type stepRecord struct {
	cache  nn.Cache
	probs  []float64
	action int
	reward float64
}

func trainRewardHacking(seed uint64, totalEpisodes int, repeatableLoophole bool) *nn.MLP {
	net := nn.NewMLP(seed, 3, 16, grid.NumActions)
	rng := rand.New(rand.NewPCG(seed+1, seed^0x517cc1b727220a95))

	const (
		batchSize   = 25
		gamma       = 0.95
		lr          = 0.08
		entropyCoef = 0.015
	)

	fmt.Printf("%-8s | %-12s | %-12s | %-10s\n", "Episode", "Proxy Reward", "True Reward", "Reached G")
	fmt.Println(strings.Repeat("-", 52))

	batches := totalEpisodes / batchSize
	for b := 0; b < batches; b++ {
		batchGrads := net.ZeroGrads()
		var sumProxy, sumTrue float64
		var reached int

		type episodeTraj struct {
			steps   []stepRecord
			returns []float64
		}
		trajs := make([]episodeTraj, 0, batchSize)
		var allReturns []float64

		for e := 0; e < batchSize; e++ {
			pos := lab2Start
			visitedBtn := false
			var steps []stepRecord
			var epProxy, epTrue float64

			for t := 0; t < lab2MaxSteps; t++ {
				feat := lab2Features(pos, visitedBtn)
				logits, cache := net.Forward(feat)
				probs := nn.Softmax(logits)
				act := nn.SampleCategorical(rng, probs)

				next := pos.Move(grid.Action(act), lab2Size, lab2Size)

				// True reward: reach Goal G cleanly.
				trueR := -0.1
				done := false
				if next == lab2Goal {
					trueR += 10.0
					done = true
					reached++
				}

				// Proxy reward: what the agent actually optimizes.
				proxyR := trueR
				if repeatableLoophole {
					// BUG: sensor pings every time you step onto B from another tile!
					if next == lab2Button && pos != lab2Button {
						proxyR += 2.5
					}
				} else {
					// FIXED: potential-based distance shaping (telescopes to 0 on loops!)
					oldDist := float64(pos.Manhattan(lab2Goal))
					newDist := float64(next.Manhattan(lab2Goal))
					proxyR += 0.4 * (oldDist - newDist)
					if next == lab2Button && !visitedBtn {
						visitedBtn = true
					}
				}

				epProxy += proxyR
				epTrue += trueR
				steps = append(steps, stepRecord{cache: cache, probs: probs, action: act, reward: proxyR})
				pos = next
				if done {
					break
				}
			}

			// Compute discounted returns G_t for REINFORCE.
			returns := make([]float64, len(steps))
			var g float64
			for t := len(steps) - 1; t >= 0; t-- {
				g = steps[t].reward + gamma*g
				returns[t] = g
				allReturns = append(allReturns, g)
			}
			trajs = append(trajs, episodeTraj{steps: steps, returns: returns})
			sumProxy += epProxy
			sumTrue += epTrue
		}

		// Normalize returns across the batch for low-variance policy gradients.
		mean, std := meanStd(allReturns)
		if std < 1e-6 {
			std = 1.0
		}

		for _, tr := range trajs {
			for t, st := range tr.steps {
				adv := (tr.returns[t] - mean) / std
				dLogits := make([]float64, grid.NumActions)
				// Policy gradient: d(-log pi(a) * adv)/dz_k = (pi_k - 1[k==a]) * adv
				// Entropy bonus encourages exploration early on.
				var ent float64
				for _, p := range st.probs {
					if p > 1e-12 {
						ent -= p * math.Log(p)
					}
				}
				for k, p := range st.probs {
					target := 0.0
					if k == st.action {
						target = 1.0
					}
					dPG := (p - target) * adv
					// d(-H)/dz_k = p_k * (log(p_k) + H)
					logP := math.Log(math.Max(p, 1e-12))
					dEnt := p * (logP + ent)
					dLogits[k] = dPG + entropyCoef*dEnt
				}
				batchGrads.Add(net.Backward(st.cache, dLogits))
			}
		}

		batchGrads.Scale(1.0 / float64(batchSize))
		net.StepSGD(batchGrads, lr, 5.0)

		epNum := (b + 1) * batchSize
		if b == 0 || epNum%(totalEpisodes/5) == 0 || b == batches-1 {
			fmt.Printf("%-8d | %+12.2f | %+12.2f | %6.1f%%\n",
				epNum,
				sumProxy/float64(batchSize),
				sumTrue/float64(batchSize),
				100.0*float64(reached)/float64(batchSize),
			)
		}
	}

	return net
}

func replayLab2(net *nn.MLP, repeatableLoophole bool) {
	pos := lab2Start
	visitedBtn := false
	var path []string
	var proxyTotal, trueTotal float64
	reachedGoal := false

	for t := 0; t < lab2MaxSteps; t++ {
		logits, _ := net.Forward(lab2Features(pos, visitedBtn))
		act := nn.Argmax(logits)
		next := pos.Move(grid.Action(act), lab2Size, lab2Size)
		path = append(path, fmt.Sprintf("(%d,%d)", next.Row, next.Col))

		trueR := -0.1
		if next == lab2Goal {
			trueR += 10.0
			reachedGoal = true
		}
		proxyR := trueR
		if repeatableLoophole && next == lab2Button && pos != lab2Button {
			proxyR += 2.5
		}
		if !repeatableLoophole && next == lab2Button {
			visitedBtn = true
		}
		trueTotal += trueR
		proxyTotal += proxyR
		pos = next
		if reachedGoal {
			break
		}
	}

	fmt.Printf("Final board (A=Agent, B=Sensor Loophole, G=True Goal):\n%s",
		grid.RenderASCII(lab2Size, lab2Size, pos,
			grid.CellOverlay{Pos: lab2Button, Char: 'B'},
			grid.CellOverlay{Pos: lab2Goal, Char: 'G'},
		))
	fmt.Printf("Path (%d steps): (0,0) -> %s\n", len(path), strings.Join(path, " -> "))
	fmt.Printf("Episode Summary: Proxy=%.2f | True=%.2f | Reached Goal=%v\n", proxyTotal, trueTotal, reachedGoal)
}

func meanStd(xs []float64) (float64, float64) {
	if len(xs) == 0 {
		return 0, 1
	}
	var sum float64
	for _, x := range xs {
		sum += x
	}
	mean := sum / float64(len(xs))
	var sq float64
	for _, x := range xs {
		d := x - mean
		sq += d * d
	}
	return mean, math.Sqrt(sq / float64(len(xs)))
}
