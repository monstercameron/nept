package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
)

// network is one of the learned models the range runs each frame.
type network struct {
	Name, Job string
	Weights   []float64
}

// loadNetworks reads the models the range ships with, so the counts and the
// drawings on the page are the deployed numbers and cannot drift from them.
func loadNetworks(root string) ([]network, error) {
	var lab struct {
		Light struct{ Weights []float64 }
	}
	if err := readJSON(filepath.Join(root, "demo", "public", "models", "networks.json"), &lab); err != nil {
		return nil, err
	}
	list := []network{
		{Name: "Surface light", Job: "Estimates how the light on a surface has changed while it waits for its next traced update.", Weights: lab.Light.Weights},
		{Name: "Reflections", Job: "Blends fresh reflection rays with nearby samples and the previous frame.", Weights: nil},
		{Name: "Shadows", Job: "Chooses between a wide and a tight shadow estimate, and how much earlier shadow to keep.", Weights: nil},
		{Name: "Final image", Job: "Decides how far each pixel can lean on its neighbors and its own history.", Weights: nil},
	}
	for i, file := range []string{"", "reflection.json", "shadow-fast.json", "resolve.json"} {
		if file == "" {
			continue
		}
		var model struct{ Weights []float64 }
		if err := readJSON(filepath.Join(root, "demo", "src", "range", file), &model); err != nil {
			return nil, err
		}
		list[i].Weights = model.Weights
	}
	for _, n := range list {
		if len(n.Weights) == 0 {
			return nil, fmt.Errorf("the %q model has no weights", n.Name)
		}
	}
	return list, nil
}

func readJSON(path string, into any) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, into); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

// total is the number of learned parameters in all the networks.
func total(networks []network) int {
	sum := 0
	for _, n := range networks {
		sum += len(n.Weights)
	}
	return sum
}

// thousands writes n with comma separators.
func thousands(n int) string {
	s := strconv.Itoa(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

const (
	weightColumns = 48
	weightLimit   = 2.0 // values beyond this draw at full strength
)

// weightSteps is a diverging ramp: blue for negative, amber for positive and a
// neutral step around zero.
var weightSteps = []string{"#74B0DE", "#42749B", "#29485C", "#232C30", "#573F1A", "#A9731C", "#FFB23E"}

// weightStep places a weight on the ramp. The square root keeps the many small
// weights apart.
func weightStep(w float64) int {
	mid := len(weightSteps) / 2
	strength := math.Sqrt(math.Min(math.Abs(w), weightLimit) / weightLimit)
	step := int(math.Round(strength * float64(mid)))
	if w < 0 {
		return mid - step
	}
	return mid + step
}

// weightMap draws every weight of a network as one square, in storage order.
// Equal colors share a path, which keeps a thousand marks small.
func weightMap(n network) h.Node {
	paths := make([]strings.Builder, len(weightSteps))
	for i, w := range n.Weights {
		fmt.Fprintf(&paths[weightStep(w)], "M%d %dh.84v.84h-.84z", i%weightColumns, i/weightColumns)
	}
	rows := (len(n.Weights) + weightColumns - 1) / weightColumns
	items := []h.Item{weightSheet, h.ViewBox(fmt.Sprintf("0 0 %d %d", weightColumns, rows)), h.Role("img"),
		h.Aria("label", fmt.Sprintf("The %d learned numbers of the %s network", len(n.Weights), strings.ToLower(n.Name)))}
	for i := range paths {
		if paths[i].Len() > 0 {
			items = append(items, h.Path(h.Fill(weightSteps[i]), h.D(paths[i].String())))
		}
	}
	return h.Svg(items...)
}
