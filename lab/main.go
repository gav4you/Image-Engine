// Command lab checks the records of the experiments, repeats experiments and starts new ones. It's the same in
// all our projects, see "One lab for all projects" in README.md.
package main

import (
	"fmt"
	"os"
)

const usage = `Run it in the folder lab:

	go run . check                   are the records complete, and do their links work?
	go run . run EXP-051             repeat an experiment on this computer
	go run . run -n 300 EXP-051      repeat it 300 times, and say what that shows
	go run . new NAME "QUESTION?"    start an experiment
	go run . plan -weekly            what GitHub repeats every week, see plan.go
	go run . copy ../../npmgo        give another repository the lab, or its newest version
`

func main() {
	commands := map[string]func(args []string) error{
		"check": checkCommand,
		"run":   runCommand,
		"new":   newCommand,
		"plan":  planCommand,
		"copy":  copyCommand,
	}
	if len(os.Args) < 2 || commands[os.Args[1]] == nil {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	if err := commands[os.Args[1]](os.Args[2:]); err != nil {
		fmt.Fprintln(os.Stderr, "lab:", err)
		os.Exit(1)
	}
}
