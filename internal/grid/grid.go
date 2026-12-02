// Package grid provides a minimal 2D AI Safety Gridworld and ASCII renderer
// shared across the alignment labs.
package grid

import (
	"fmt"
	"strings"
)

// Action represents the 4 cardinal movements on the grid.
type Action int

const (
	Up Action = iota
	Down
	Left
	Right
	NumActions = 4
)

func (a Action) String() string {
	switch a {
	case Up:
		return "UP"
	case Down:
		return "DOWN"
	case Left:
		return "LEFT"
	case Right:
		return "RIGHT"
	default:
		return "?"
	}
}

// Pos is a (Row, Col) coordinate on a Height x Width grid.
type Pos struct {
	Row int
	Col int
}

// Move applies an action and clamps to the grid boundaries.
func (p Pos) Move(a Action, height, width int) Pos {
	r, c := p.Row, p.Col
	switch a {
	case Up:
		r--
	case Down:
		r++
	case Left:
		c--
	case Right:
		c++
	}
	if r < 0 {
		r = 0
	}
	if r >= height {
		r = height - 1
	}
	if c < 0 {
		c = 0
	}
	if c >= width {
		c = width - 1
	}
	return Pos{Row: r, Col: c}
}

// Manhattan returns the L1 distance between two grid positions.
func (p Pos) Manhattan(other Pos) int {
	dr := p.Row - other.Row
	if dr < 0 {
		dr = -dr
	}
	dc := p.Col - other.Col
	if dc < 0 {
		dc = -dc
	}
	return dr + dc
}

// CellOverlay lets a lab mark special tiles (goal, loophole, trail, etc.) when rendering.
type CellOverlay struct {
	Pos  Pos
	Char rune
}

// RenderASCII prints a bordered grid with the agent 'A' and any overlaid tiles.
func RenderASCII(height, width int, agent Pos, overlays ...CellOverlay) string {
	cells := make([][]rune, height)
	for r := 0; r < height; r++ {
		cells[r] = make([]rune, width)
		for c := 0; c < width; c++ {
			cells[r][c] = '.'
		}
	}

	for _, ov := range overlays {
		if ov.Pos.Row >= 0 && ov.Pos.Row < height && ov.Pos.Col >= 0 && ov.Pos.Col < width {
			cells[ov.Pos.Row][ov.Pos.Col] = ov.Char
		}
	}
	if agent.Row >= 0 && agent.Row < height && agent.Col >= 0 && agent.Col < width {
		cells[agent.Row][agent.Col] = 'A'
	}

	var b strings.Builder
	border := "+" + strings.Repeat("--", width) + "-+\n"
	b.WriteString(border)
	for r := 0; r < height; r++ {
		b.WriteString("| ")
		for c := 0; c < width; c++ {
			fmt.Fprintf(&b, "%c ", cells[r][c])
		}
		b.WriteString("|\n")
	}
	b.WriteString(border)
	return b.String()
}
