package main

import (
	"flag"
	"fmt"
	"os"

	"alignment-lab/internal/labs"
)

func main() {
	seed := flag.Uint64("seed", 42, "deterministic RNG seed for reproducible experiments")
	episodes := flag.Int("episodes", 0, "override training episodes for RL labs (Labs 2 & 3; 0 = lab default)")
	beta := flag.Float64("beta", 2.0, "KL-divergence penalty coefficient for Lab 4 (RLHF)")
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Alignment Lab — Pure Go Neural Network & AI Alignment Sandbox\n\n")
		fmt.Fprintf(os.Stderr, "Usage:\n  go run ./cmd/lab [flags] <1|2|3|4|all>\n\n")
		fmt.Fprintf(os.Stderr, "Labs:\n")
		fmt.Fprintf(os.Stderr, "  1    Neural Net from Scratch (Forward, BCE Loss, Backprop)\n")
		fmt.Fprintf(os.Stderr, "  2    Outer Alignment & Reward Hacking (Specification Gaming)\n")
		fmt.Fprintf(os.Stderr, "  3    Inner Alignment & Goal Misgeneralization (Distributional Shift)\n")
		fmt.Fprintf(os.Stderr, "  4    RLHF, Reward Modeling & Goodhart's Law (KL Regularization)\n")
		fmt.Fprintf(os.Stderr, "  all  Run all 4 labs sequentially\n\n")
		fmt.Fprintf(os.Stderr, "Flags:\n")
		flag.PrintDefaults()
	}
	flag.Parse()

	target := "all"
	if flag.NArg() > 0 {
		target = flag.Arg(0)
	}

	switch target {
	case "1":
		labs.RunLab1(*seed)
	case "2":
		labs.RunLab2(*seed, *episodes)
	case "3":
		labs.RunLab3(*seed, *episodes)
	case "4":
		labs.RunLab4(*seed, *beta)
	case "all":
		labs.RunLab1(*seed)
		labs.RunLab2(*seed, *episodes)
		labs.RunLab3(*seed, *episodes)
		labs.RunLab4(*seed, *beta)
	default:
		fmt.Fprintf(os.Stderr, "unknown lab %q (expected 1, 2, 3, 4, or all)\n\n", target)
		flag.Usage()
		os.Exit(1)
	}
}
