package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

func runCommand(args []string) error {
	flags := flag.NewFlagSet("run", flag.ExitOnError)
	runs := flags.Int("n", 1, "how many times")
	flags.Parse(args)
	all, err := records(os.DirFS(".."))
	if err != nil {
		return err
	}
	r, err := find(all, flags.Arg(0))
	if err != nil {
		return err
	}
	if r.command() == nil {
		return fmt.Errorf("%s doesn't say how to repeat it", r.folder)
	}
	if *runs < 1 {
		return errors.New("-n has to be 1 or more")
	}
	return repeat(os.Stdout, r, filepath.Join("experiments", r.folder), *runs)
}

// repeat runs the experiment in dir and says how often it failed. Its output is only
// interesting if there is one run, or if a run fails.
func repeat(w io.Writer, r record, dir string, runs int) error {
	fmt.Fprintf(w, "%s: %s\n%s\n\n", r.id(), r.row("Question"), environment())
	failed := 0
	start := time.Now()
	for i := 1; i <= runs; i++ {
		cmd := exec.Command(r.command()[0], r.command()[1:]...)
		cmd.Dir = dir
		var output strings.Builder
		cmd.Stdout = &output
		if runs == 1 {
			cmd.Stdout = w
		}
		cmd.Stderr = cmd.Stdout
		if err := cmd.Run(); err != nil {
			failed++
			fmt.Fprintf(w, "%sRun %d failed: %v\n\n", output.String(), i, err)
		}
	}
	took := time.Since(start).Round(time.Second)
	if failed > 0 {
		return fmt.Errorf("%d of %d runs failed, in %v. One failure is a failure", failed, runs, took)
	}
	fmt.Fprintf(w, "\n%s gave the recorded result in %d of %d runs, in %v.\n", r.id(), runs, runs, took)
	fmt.Fprintf(w, "What fails less than %s of the time can still look like this (95%% confidence).\n", percent(bound(runs)))
	return nil
}

// bound is the highest rate of failure, from 0 to 1, that fits to this many runs without a failure:
// with a higher one, fewer than 5 in 100 such series would be without a failure.
func bound(runs int) float64 { return 1 - math.Pow(0.05, 1/float64(runs)) }

func percent(rate float64) string { return fmt.Sprintf("%.2g%%", 100*rate) }

// environment describes this computer and the version of the lab.
func environment() string {
	parts := []string{
		runtime.GOOS + "/" + runtime.GOARCH,
		fmt.Sprintf("%d processors", runtime.NumCPU()),
		runtime.Version(),
	}
	if commit, err := exec.Command("git", "describe", "--always", "--dirty", "--abbrev=12").Output(); err == nil {
		parts = append(parts, "commit "+strings.TrimSpace(string(commit)))
	}
	return strings.Join(append(parts, time.Now().UTC().Format("2 January 2006, 15:04 UTC")), ", ")
}
