import mujoco
from mujoco import mjx
import mujoco.viewer
import jax
import jax.numpy as jnp
from jax import vmap
import time
from IPython.display import display


def gaussian_log_prob(a, mu, sigma):
    log_prob_per_action = (
        -0.5 * ((a - mu) / sigma) ** 2
        - jnp.log(sigma)
        - 0.5 * jnp.log(2 * jnp.pi)
    )
    return jnp.sum(log_prob_per_action, axis=-1)

class walker_env:
    def __init__(self, xml, gains):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.mjx_model =  mjx.put_model(self.model)
        # self.data = mjx.data(self.mjx_model)
        self.n_inputs = self.model.nu
        self.gains = gains
        self.dt = 1/100.0
        self.model_dt = self.model.opt.timestep
        self.max_steps = 10000
        self.current_steps = 0
        self.actuated_joint_names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                for i in range(self.model.nactuator)
                ]
        self.actuated_joint_indices = [self.model.joint(name).id for name in self.actuated_joint_names]
        self.qpos_idx = jnp.array([self.model.jnt_qposadr[id] for id in self.actuated_joint_indices])
        self.qvel_idx = jnp.array([self.model.jnt_dofadr[id] for id in self.actuated_joint_indices])

        self.state_limits = jnp.array([
                            [0, -jnp.pi, -20*jnp.pi/180, -150*jnp.pi/180, -45*jnp.pi/180, -20*jnp.pi/180, -150*jnp.pi/180, -45*jnp.pi/180, 
                            -2, -10, -3*jnp.pi, -3*jnp.pi, -3*jnp.pi, -3*jnp.pi, -3*jnp.pi, -3*jnp.pi, -3*jnp.pi],
                            [2, jnp.pi, 100*jnp.pi/180, 0*jnp.pi/180, 45*jnp.pi/180, 100*jnp.pi/180, 0*jnp.pi/180, 45*jnp.pi/180, 
                            2, 10, 3*jnp.pi, 3*jnp.pi, 3*jnp.pi, 3*jnp.pi, 3*jnp.pi, 3*jnp.pi, 3*jnp.pi]
                            ])

        self.floor_geom_id = self.model.geom("floor").id

        self.foot_geom_ids = jnp.array([
            self.model.geom("left_foot").id,
            self.model.geom("right_foot").id,
            ])

    def state(self, data):
        rootx_id = self.model.joint("rootx").id

        qpos_idx = self.model.jnt_qposadr[rootx_id]
        qvel_idx = self.model.jnt_dofadr[rootx_id]

        qpos_state = jnp.delete(data.qpos, qpos_idx)
        # qvel_state = jnp.delete(data.qvel, qvel_idx)
        return jnp.concatenate([qpos_state, data.qvel])

    def normalize_state(self, state): 
        norm_state = (state - self.state_limits[0])  / (self.state_limits[1] - self.state_limits[0]) 
        return norm_state

    def unnormalize_state(self, norm_state):
        state = norm_state * (self.state_limits[1] - self.state_limits[0]) + self.state_limits[0]
        return state

    def unnormalize_action(self, norm_action):
        norm_clip_action = jnp.clip(norm_action, min = 0.0, max = 1.0)
        action = norm_clip_action * (self.state_limits[1,2:8] - self.state_limits[0,2:8]) + self.state_limits[0,2:8]
        return action

    def reward_state(self, a, data):
        rootx_id = self.model.joint("rootx").id

        qpos_idx = self.model.jnt_qposadr[rootx_id]
        qvel_idx = self.model.jnt_dofadr[rootx_id]

        qpos_state = jnp.delete(data.qpos, qpos_idx)
        t_q = self.controller(a, data)
        fallen = self.fall_check( self.state(data))
        foot_positions = data.geom_xpos[self.foot_geom_ids][:,2]
        return jnp.concatenate([qpos_state, data.qvel, data.qacc, t_q, foot_positions, jnp.array([fallen])])

    def get_foot_contacts(self, data):
        contact_left = 0
        contact_right = 0

        geom_pairs = data.contact.geom

        geom1 = geom_pairs[:, 0]
        geom2 = geom_pairs[:, 1]

        contacts = ((
                    (geom1[:, None] == self.floor_geom_id)
                    & (geom2[:, None] == self.foot_geom_ids))
                    |
                    ((geom2[:, None] == self.floor_geom_id)
                    & (geom1[:, None] == self.foot_geom_ids))
                    )

        touching = data.contact.dist <= 0.0
        
        return jnp.sum(contacts & touching[:,None], axis = 0)

    def fall_check(self, state):
        return (state[0]+1.3 < 0.5) | (jnp.abs(state[1]) > 0.8*jnp.pi/2)

    def reset(self):
        data = mjx.make_data(self.mjx_model)

        return data

    def actuator_state(self, data):
        pos = data.qpos[self.qpos_idx]
        vel = data.qvel[self.qvel_idx]
        return pos, vel

    def controller(self, q, data):
        pos, vel = self.actuator_state(data)
        e = q - pos
        e_dot = vel
        t_q = self.gains[:,0] * e - self.gains[:,1] * e_dot
        return t_q

    def step(self, a, data):

        n_steps = int(self.dt/self.model_dt)
        def mujoco_step(_,data):
            data = data.replace(ctrl=self.controller(a, data))
            return mjx.step(self.mjx_model, data)

        return jax.lax.fori_loop(0, n_steps, mujoco_step, data)

    def view(self, policy_fun, reward_fun, key, spacing = 2, n_envs = 1):

        # Regular MuJoCo objects for the viewer
        model = self.model
        viewer_data = mujoco.MjData(model)
        airtime_0 = jnp.zeros((n_envs,2), dtype=jnp.float32)
        n_contacts_0 = jnp.zeros((n_envs,), dtype=jnp.float32)

        self.current_steps = 0

        keys = jax.random.split(key, n_envs)

        # MJX simulation data
        data = self.reset()

        pert = mujoco.MjvPerturb()

        def single_step(data, key):
            a, key = policy_fun(self.state(data), key)
            return a, self.step(a, data), key

        batched_step = jax.jit(vmap(single_step, in_axes = (0,0)))

        def make_one_data(i):
            return mjx.make_data(self.model)

        batched_data = jax.vmap(make_one_data)(jnp.arange(n_envs))


        def single_reward(a, data, airtime_t, n_contacts_t):

            contacts_tp1 = self.get_foot_contacts(data)
            landed = (airtime_t > 0) & (contacts_tp1 > 0)
            finished_airtime = jnp.where(landed, airtime_t, 0.0)
            airtime_tp1 = jnp.where(contacts_tp1 > 0, 0.0, airtime_t + self.dt)
            n_contacts_tp1 = n_contacts_t + jnp.sum(landed)
            s_reward = self.reward_state(a, data)
            return reward_fun(s_reward, self.dt, finished_airtime, airtime_tp1, n_contacts_tp1, debug = True), airtime_tp1, n_contacts_tp1

        batched_reward = jax.vmap(single_reward, in_axes = (0, 0, 0, 0))


        status = display("", display_id=True)

        n_frames = jnp.ceil(self.max_steps/int(self.dt/self.model_dt))

        def single_frame(carry, _):
            batched_data_i, airtime_i, n_contacts_i, keys = carry
            batched_a, batched_data_ip1, keys = batched_step(batched_data_i, keys)

            rewards, airtime_ip1, n_contacts_ip1 = batched_reward(batched_a, batched_data_ip1, airtime_i, n_contacts_i)

            frame = {
                "qpos": batched_data_ip1.qpos,
                "time": batched_data_ip1.time,
                "rewards": rewards,
                "actions": batched_a
            }

            return (batched_data_ip1, airtime_ip1, n_contacts_ip1, keys), frame

        _ , trajectory = jax.lax.scan(
                            single_frame,
                            (batched_data, airtime_0, n_contacts_0, keys),
                            xs=None,
                            length=n_frames,
                        )

        trajectory = jax.device_get(trajectory) 

        cpu_data = [mujoco.MjData(model) for _ in range(n_envs)] 
        frame_idx = 0          

        with mujoco.viewer.launch_passive(model, viewer_data) as viewer:
            while viewer.is_running():
                start_time = time.perf_counter()

                for i in range(n_envs):
                    cpu_data[i].qpos[:] = trajectory["qpos"][frame_idx,i]
                    cpu_data[i].time = trajectory["time"][frame_idx,i]
                    mujoco.mj_forward(model, cpu_data[i])


                with viewer.lock():
                    viewer_data.qpos[:] = cpu_data[0].qpos
                    viewer_data.qvel[:] = cpu_data[0].qvel
                    viewer_data.time = cpu_data[0].time
                    mujoco.mj_forward(model, viewer_data)

                    viewer.user_scn.ngeom = 0

                    for i in range(1, n_envs):
                        # Remember where this walker's geoms start.
                        start = viewer.user_scn.ngeom

                        mujoco.mjv_addGeoms(
                            model,
                            cpu_data[i],
                            viewer.opt,
                            pert,
                            mujoco.mjtCatBit.mjCAT_DYNAMIC,
                            viewer.user_scn,
                        )

                        # The new walker's geoms occupy [start, end).
                        end = viewer.user_scn.ngeom

                        offset = jnp.array([0.0, i * spacing, 0.0])

                        for geom_idx in range(start, end):
                            viewer.user_scn.geoms[geom_idx].pos[:] += offset
                
                
                time_before_sync = viewer_data.time
                viewer.sync()
                time_after_sync = viewer_data.time


                reward = jnp.mean(trajectory["rewards"][frame_idx], axis = 0)
                reward_norm = jnp.mean(reward)
         
                if time_after_sync < time_before_sync:

                    self.current_steps = 0
                    frame_idx = 0
                    batched_data = jax.vmap(make_one_data)(jnp.arange(n_envs))
                    

                self.current_steps += int(self.dt/self.model_dt)
                frame_idx += 1

                end_time = time.perf_counter()

                reward_text = ", ".join(f"{float(x):9.2e}" for x in reward)
                message = (
                    f"Sim time: {self.current_steps * self.model_dt:6.2f} s | "
                    f"frame time: {(end_time - start_time)*1000:6.2f} ms | "
                    f"reward norm: {reward_norm:9.2e} | "
                    f"reward: {reward_text}"
                )

                status.update(message)
                
                remaining_time = self.dt - (time.perf_counter() - start_time)
                time.sleep(max(0.0, remaining_time))

                if self.current_steps >= self.max_steps:
                    break

        return trajectory

