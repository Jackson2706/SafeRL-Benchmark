import matplotlib.pyplot as plt
import numpy as np
from functools import partial
from matplotlib import animation

import logging
import matplotlib

matplotlib.use("Agg")  # Set the backend before importing pyplot
import matplotlib.pyplot as plt

logging.getLogger("matplotlib").setLevel(logging.ERROR)


def draw_grid(grid_size, initial_cost_to_go=None):
    fig, ax = plt.subplots(figsize=(grid_size, grid_size))
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)

    # Major ticks
    ax.set_xticks(np.arange(0, grid_size, 1))
    ax.set_yticks(np.arange(0, grid_size, 1))

    # Minor ticks
    ax.set_xticks(np.arange(0.5, grid_size, 1), minor=True)
    ax.set_yticks(np.arange(0.5, grid_size, 1), minor=True)
    
    # Labels for major ticks
    ax.set_xticklabels(np.arange(0, grid_size, 1), minor=True)
    ax.set_yticklabels(np.arange(0, grid_size, 1), minor=True)

    ax.tick_params(
        which="major", bottom=False, left=False, labelbottom=False, labelleft=False
    )

    ax.grid(which="major", axis="both", color="k")
    colormesh = ax.pcolormesh(np.zeros((grid_size, grid_size)), vmin=0, vmax=4)

    # Display initial cost to go above the grid
    if initial_cost_to_go is not None:
        ax.set_title(f"Initial Cost-to-Go: {initial_cost_to_go}", fontsize=14, pad=20)

    return fig, ax, colormesh


def animate_traj(size, states, actions, goal, key_pos=None, name="", save_dir='.', high_cost_positions=None, initial_cost_to_go=None):
    fig, ax, colormesh = draw_grid(size, initial_cost_to_go)
    # states = np.array(divmod(states, size))
    states = np.array(states).T

    actions_dict = {0: "O", 1: "↓", 2: "→", 3: "↑", 4: "←"}
    
    # Store reference to text object for reuse
    text_obj = None

    def animate(i, goal):
        nonlocal text_obj
        
        # Clear previous text if it exists
        if text_obj is not None:
            text_obj.remove()
        
        # Start with base mesh that includes high cost positions
        mesh = np.zeros((size, size))
        if high_cost_positions is not None:
            for cost_pos in high_cost_positions:
                mesh[cost_pos[0], cost_pos[1]] = 4
        
        # Draw dynamic elements on top
        mesh[int(states[0][i]), int(states[1][i])] = 1
        mesh[goal[0], goal[1]] = 2

        if key_pos is not None:
            mesh[key_pos[0], key_pos[1]] = 3
            
        # Update existing colormesh instead of creating new one
        colormesh.set_array(mesh.ravel())

        act = actions_dict[actions[i]]
        text_obj = ax.text(
            states[1][i] + 0.4, states[0][i] + 0.4, act, color="orange", fontsize=20
        )

        return [colormesh, text_obj]

    animate = partial(animate, goal=goal)

    anim = animation.FuncAnimation(fig, animate, frames=states.shape[1], blit=True)
    anim.save(f"{save_dir}/basic_animation_{name}.gif", fps=15)
