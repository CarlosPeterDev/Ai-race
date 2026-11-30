# Stride Lab — AI Race Lab

A browser-based 3D locomotion and evolutionary training prototype.

## Run

Serve this folder with any static server or deploy it to Vercel. Three.js is loaded as an ES module from jsDelivr, so an internet connection is required for the 3D renderer.

## Features

- 3D low-poly articulated runner and track visualization
- Evolutionary population search with elitism, mutation, champion selection and hall of fame
- Configurable simulation speed, population, mutation, track length and terrain mode
- Browser-local checkpoint persistence and JSON import/export
- Fitness history and foot-contact counter

## Current limitation

This first rebuild uses a lightweight locomotion approximation and evolutionary policy search. It is a prototype, not yet a full rigid-body simulation or a trained neural-network policy. The next milestone is replacing the approximation with a proper articulated physics engine and sensor-driven policy while retaining checkpoint versioning.
