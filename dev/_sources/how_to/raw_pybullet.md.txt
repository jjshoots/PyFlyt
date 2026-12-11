# Use raw PyBullet calls and read collisions

This guide shows how to call PyBullet directly on a live simulation and how to read contacts.
The Aviary owns its PyBullet client. The client is `aviary.client`.
The snippets of this page run in order as one script.

## Call PyBullet through the client

1. Build an Aviary.

   ```python
   import numpy as np

   from PyFlyt.core import AviaryConfig
   from PyFlyt.core.vehicles import FIXEDWING_DEFAULT, QUADX_CF2X

   aviary = AviaryConfig(
       drones=[QUADX_CF2X, FIXEDWING_DEFAULT.with_pose(start_pos=(5.0, 0.0, 5.0))]
   ).instantiate(np_random=np.random.default_rng(0))
   ```

2. Call a PyBullet function on `aviary.client`.

   ```python
   print(aviary.client.getNumBodies())  # the floor and 2 vehicles: 3
   ```

Use `aviary.client` for each PyBullet call that the Aviary does not supply.

## Add a body to the simulation

1. Load the body with `loadOBJ`. This example uses the duck model of `pybullet_data`.

   ```python
   from PyFlyt.core import loadOBJ, obj_collision, obj_visual

   duck_id = loadOBJ(
       aviary,
       visualId=obj_visual(aviary, "duck.obj"),
       collisionId=obj_collision(aviary, "duck.obj"),
       baseMass=1.0,
       basePosition=(0.0, 3.0, 3.0),
   )
   ```

2. Change the body with the client, if necessary.

   ```python
   aviary.client.changeDynamics(duck_id, -1, lateralFriction=0.5)
   aviary.step()
   ```

`loadOBJ` registers the new body for contacts.
If you add a body with a raw PyBullet call, call `aviary.register_all_new_bodies()` after it.
Then `contact_array` includes the new body.

```{warning}
A body that you add to a live Aviary is not in the config tree.
`config.hash` does not include the body, and `aviary.reset()` removes the body.
```

## Read collisions

`aviary.contact_array` is a boolean matrix. Its indices are PyBullet body ids.
`contact_array[a, b]` is `True` if body `a` touched body `b` in the last `step()`.

1. Get the body id of the vehicle from `Id`. The id of the floor is `aviary.planeId`.

   ```python
   quad_id = aviary.drones[0].Id
   ```

2. Read one pair of bodies.

   ```python
   print(bool(aviary.contact_array[quad_id, aviary.planeId]))  # False
   ```

3. Read one row to find a contact with any body.

   ```python
   print(bool(np.any(aviary.contact_array[quad_id])))  # False
   ```

4. Close the simulation.

   ```python
   aviary.disconnect()
   ```

## Related pages

- [The Aviary](../concepts/aviary) explains what the Aviary owns.
- [Save and load a Config](save_load_config) shows what the config tree contains.
