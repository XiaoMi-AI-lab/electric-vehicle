import numpy as np

from env import P_PTC_MAX_W, Q_HP_MAX_W, Q_HP_MIN_W

EXPERTS = {}  # filled at the end of the module: scenario -> expert class

class LowTempExpertFullAligned:
    """
    低温专家策略（对齐你当前 _get_obs() 19维）：
    - mode 余热回收：Tin_f/Tin_r(冷却液入口) < Tm_f/Tm_r -> 开对应电机余热回收
      mode: 1无, 2前, 3后, 4前后
    - 热泵/PTC：Tb 阈值策略 + 以 Tin_batt 为目标的反馈(P控制，带死区)
    - 流量：恒最大 12 L/min
    - 驱动/制动判断：优先用电机总电功率符号，其次用扭矩符号兜底
      alpha_f：
        驱动：0.40（前40后60）
        制动：0.55（前55后45）
    """

    # obs索引（严格按你贴的 _get_obs()）
    IDX = dict(
        e_v=0, v=1, v_ref=2, SOC=3,
        Tb=4, Tin_batt=5, Tout_batt=6,
        Tm_f=7, Tin_f=8, Tout_f=9,
        Tm_r=10, Tin_r=11, Tout_r=12,
        mode=13, mdot=14,
        Pelec_f=15, Pelec_r=16,
        T_mf=17, T_mr=18,
    )

    def __init__(
        self,
        action_space,
        P_scale_W=100_000.0,
        T_scale_Nm=300.0,
        # Tin_batt 反馈控制参数
        Kp_hp=10.0,
        Kp_ptc=250.0,
        deadband_degC=0.5,
        # 制动判断阈值：避免0附近抖动
        brake_eps_W=300.0,
        brake_eps_Nm=5.0,
    ):
        self.action_space = action_space
        self.P_scale = float(P_scale_W)
        self.T_scale = float(T_scale_Nm)

        self.Kp_hp = float(Kp_hp)
        self.Kp_ptc = float(Kp_ptc)
        self.deadband = float(deadband_degC)

        self.brake_eps_W = float(brake_eps_W)
        self.brake_eps_Nm = float(brake_eps_Nm)

    # ---------- encoders: 物理量 -> [-1,1]（与你_decode_action严格对应） ----------
    @staticmethod
    def enc_P_ptc(P):  # 0..5000 W，与 env.decode_action 对应
        P = np.clip(P, 0.0, P_PTC_MAX_W)
        return 2.0 * (P / P_PTC_MAX_W) - 1.0

    @staticmethod
    def enc_Q_hp(Q):   # -8000..1000 W（正制热、负制冷），与 env.decode_action 对应
        Q = np.clip(Q, Q_HP_MIN_W, Q_HP_MAX_W)
        return 2.0 * (Q - Q_HP_MIN_W) / (Q_HP_MAX_W - Q_HP_MIN_W) - 1.0

    @staticmethod
    def enc_mode(mode):  # 1..4 -> a2
        mode = int(np.clip(mode, 1, 4))
        z_mid = {1: 0.125, 2: 0.375, 3: 0.625, 4: 0.875}[mode]
        return 2.0 * z_mid - 1.0

    @staticmethod
    def enc_Vdot_Lmin(Vdot):  # 0..12
        Vdot = np.clip(Vdot, 0.0, 12.0)
        return 2.0 * (Vdot / 12.0) - 1.0

    @staticmethod
    def enc_alpha_f(alpha_f):  # 0..1
        alpha_f = np.clip(alpha_f, 0.0, 1.0)
        return 2.0 * alpha_f - 1.0

    # ---------- obs -> 物理量 ----------
    def _denorm(self, o):
        def Tdeg(idx):  # 你的温度都 /50
            return float(o[idx]) * 50.0

        Tb = Tdeg(self.IDX["Tb"])
        Tin_batt = Tdeg(self.IDX["Tin_batt"])

        Tm_f  = Tdeg(self.IDX["Tm_f"])
        Tin_f = Tdeg(self.IDX["Tin_f"])
        Tm_r  = Tdeg(self.IDX["Tm_r"])
        Tin_r = Tdeg(self.IDX["Tin_r"])

        Pelec_f = float(o[self.IDX["Pelec_f"]]) * self.P_scale
        Pelec_r = float(o[self.IDX["Pelec_r"]]) * self.P_scale

        T_mf = float(o[self.IDX["T_mf"]]) * self.T_scale
        T_mr = float(o[self.IDX["T_mr"]]) * self.T_scale

        return dict(
            Tb=Tb, Tin_batt=Tin_batt,
            Tm_f=Tm_f, Tin_f=Tin_f,
            Tm_r=Tm_r, Tin_r=Tin_r,
            Pelec_f=Pelec_f, Pelec_r=Pelec_r,
            T_mf=T_mf, T_mr=T_mr
        )

    def _is_brake(self, x):
        # 1) 优先用电功率符号：Pmot<0 表示回馈（制动）
        Pmot = x["Pelec_f"] + x["Pelec_r"]
        if Pmot < -self.brake_eps_W:
            return True
        if Pmot > self.brake_eps_W:
            return False

        # 2) 0附近兜底用扭矩
        Tsum = x["T_mf"] + x["T_mr"]
        if Tsum < -self.brake_eps_Nm:
            return True
        if Tsum > self.brake_eps_Nm:
            return False

        # 3) 还在0附近：默认当作驱动（更保守，避免误判制动）
        return False

    def predict(self, obs, deterministic=True):
        obs = np.asarray(obs, dtype=np.float32)
        batched = (obs.ndim == 2)
        if not batched:
            obs = obs[None, :]

        actions = np.zeros((obs.shape[0], 6), dtype=np.float32)
        for i, o in enumerate(obs):
            actions[i] = self._policy(o)

        actions = np.clip(actions, self.action_space.low, self.action_space.high)
        return (actions if batched else actions[0]), None

    def _policy(self, o):
        x = self._denorm(o)

        # ---------- 1) 余热回收模式 ----------
        # 规则：如果“水温”比电机温度低，则回收该电机余热
        # 这里用 Tin_f/Tin_r 作为“水温”（电机冷却液入口温度）
        front_on = (x["Tin_f"] < x["Tm_f"])
        rear_on  = (x["Tin_r"] < x["Tm_r"])

        if front_on and rear_on:
            mode = 4
        elif front_on:
            mode = 2
        elif rear_on:
            mode = 3
        else:
            mode = 1

        # ---------- 2) 热泵/PTC（阈值 + Tin_batt反馈） ----------
        Tb = x["Tb"]
        Tin_batt = x["Tin_batt"]

        if Tb <= -15.0:
            Tin_target = 20.0
            Qhp_base = 0.0
            Pptc_base = 3000.0  # 会裁剪到3000
        elif Tb <= -10.0:
            Tin_target = 15.0
            Qhp_base = 1000.0
            Pptc_base = 2000.0
        elif Tb <= 5.0:
            Tin_target = 10.0
            Qhp_base = 500.0
            Pptc_base = 0.0
        else:
            Tin_target = None
            Qhp_base = 0.0
            Pptc_base = 0.0

        Qhp_cmd, Pptc_cmd = Qhp_base, Pptc_base
        if Tin_target is not None:
            e = Tin_target - Tin_batt
            if abs(e) < self.deadband:
                e = 0.0
            Qhp_cmd  = Qhp_base  + self.Kp_hp  * e
            Pptc_cmd = Pptc_base + self.Kp_ptc * e

        Qhp_cmd  = float(np.clip(Qhp_cmd,  0.0, 1000.0))
        Pptc_cmd = float(np.clip(Pptc_cmd, 0.0, 3000.0))

        # ---------- 3) 流量：恒最大 ----------
        Vdot_Lmin = 12.0

        # ---------- 4) 扭矩分配：驱动/制动 ----------
        is_brake = self._is_brake(x)
        alpha_f = 0.55 if is_brake else 0.40

        # ---------- 输出动作 [-1,1] ----------
        a = np.zeros(6, dtype=np.float32)
        a[0] = self.enc_P_ptc(Pptc_cmd)
        a[1] = self.enc_Q_hp(Qhp_cmd)
        a[2] = self.enc_mode(mode)
        a[3] = self.enc_Vdot_Lmin(Vdot_Lmin)
        a[4] = a[5] = self.enc_alpha_f(alpha_f)  # same share for driving and braking (first-round expert)
        return a

class HighTempExpertFullAligned:
    """
    高温专家策略（对齐你当前 _get_obs() 19维 + 你更新后的 _decode_action: Q_hp=5000*a[1] 可正可负，负值制冷）

    规则（按你最新描述）：
    1) 模式(mode, 1..4)：
       - 前电机温度 >80 => mode=2（前电机冷却+电池）
       - 后电机温度 >80 => mode=3（后电机冷却+电池）
       - 前后都>80      => mode=4（前后电机+电池同时冷却）
       - 否则           => mode=1（电机不冷却，电池冷却）

    2) 空调/制冷（通过控制电池入水口温度 Tin_batt）：
       - Tb > 25：无操作（Q_hp=0）
       - Tb > 35：Tin_batt 目标 20℃
       - Tb > 40：Tin_batt 目标 15℃
       - 电机冷却模式下：Tin_batt 目标仍“按电池需求”（同上），不额外改目标

       实现方式：P 控制生成 Q_hp_cmd（负值表示制冷）
         Q_hp_cmd = Kp_cool * (Tin_target - Tin_batt)
         因为 Tin_target < Tin_batt 时误差为负，Q_hp_cmd 为负 -> 制冷
         并限制 Q_hp ∈ [-5000, 0]

    3) 流量：恒最大 12 L/min

    4) 扭矩分配 alpha_f：
       - 驱动：0.40
       - 制动：0.55
       制动判断：优先用电机总电功率符号（Pmot<0 视为回收制动），0附近用扭矩兜底
    """

    IDX = dict(
        e_v=0, v=1, v_ref=2, SOC=3,
        Tb=4, Tin_batt=5, Tout_batt=6,
        Tm_f=7, Tin_f=8, Tout_f=9,
        Tm_r=10, Tin_r=11, Tout_r=12,
        mode=13, mdot=14,
        Pelec_f=15, Pelec_r=16,
        T_mf=17, T_mr=18,
    )

    def __init__(
        self,
        action_space,
        P_scale_W=100_000.0,
        T_scale_Nm=300.0,
        # 冷却控制参数
        Kp_cool=600.0,        # W/°C，建议先从 300~1000 调
        deadband_degC=0.5,    # 温度死区，减少抖动
        # 制动判断阈值
        brake_eps_W=300.0,
        brake_eps_Nm=5.0,
        # 电机冷却阈值
        Tm_cool_on_degC=60.0,
    ):
        self.action_space = action_space
        self.P_scale = float(P_scale_W)
        self.T_scale = float(T_scale_Nm)

        self.Kp_cool = float(Kp_cool)
        self.deadband = float(deadband_degC)

        self.brake_eps_W = float(brake_eps_W)
        self.brake_eps_Nm = float(brake_eps_Nm)

        self.Tm_cool_on = float(Tm_cool_on_degC)

    # ---- encoders：物理量 -> [-1,1]（与你 _decode_action 对齐） ----
    @staticmethod
    def enc_P_ptc(P):  # 0..5000 W，与 env.decode_action 对应
        P = np.clip(P, 0.0, P_PTC_MAX_W)
        return 2.0 * (P / P_PTC_MAX_W) - 1.0

    @staticmethod
    def enc_Q_hp(Q):   # -8000..1000 W（正制热、负制冷），与 env.decode_action 对应
        Q = np.clip(Q, Q_HP_MIN_W, Q_HP_MAX_W)
        return 2.0 * (Q - Q_HP_MIN_W) / (Q_HP_MAX_W - Q_HP_MIN_W) - 1.0

    @staticmethod
    def enc_mode(mode):  # 1..4 -> a[2]
        mode = int(np.clip(mode, 1, 4))
        z_mid = {1: 0.125, 2: 0.375, 3: 0.625, 4: 0.875}[mode]
        return 2.0 * z_mid - 1.0

    @staticmethod
    def enc_Vdot_Lmin(Vdot):  # 0..12 -> a[3]
        Vdot = np.clip(Vdot, 0.0, 12.0)
        return 2.0 * (Vdot / 12.0) - 1.0

    @staticmethod
    def enc_alpha_f(alpha_f):  # 0..1 -> a[4]
        alpha_f = np.clip(alpha_f, 0.0, 1.0)
        return 2.0 * alpha_f - 1.0

    def _denorm(self, o):
        def Tdeg(idx):  # 你的温度都 /50
            return float(o[idx]) * 50.0

        Tb = Tdeg(self.IDX["Tb"])
        Tin_batt = Tdeg(self.IDX["Tin_batt"])
        Tm_f = Tdeg(self.IDX["Tm_f"])
        Tm_r = Tdeg(self.IDX["Tm_r"])

        Pelec_f = float(o[self.IDX["Pelec_f"]]) * self.P_scale
        Pelec_r = float(o[self.IDX["Pelec_r"]]) * self.P_scale
        T_mf = float(o[self.IDX["T_mf"]]) * self.T_scale
        T_mr = float(o[self.IDX["T_mr"]]) * self.T_scale

        return dict(
            Tb=Tb, Tin_batt=Tin_batt,
            Tm_f=Tm_f, Tm_r=Tm_r,
            Pelec_f=Pelec_f, Pelec_r=Pelec_r,
            T_mf=T_mf, T_mr=T_mr,
        )

    def _is_brake(self, x):
        Pmot = x["Pelec_f"] + x["Pelec_r"]
        if Pmot < -self.brake_eps_W:
            return True
        if Pmot > self.brake_eps_W:
            return False

        Tsum = x["T_mf"] + x["T_mr"]
        if Tsum < -self.brake_eps_Nm:
            return True
        if Tsum > self.brake_eps_Nm:
            return False

        return False

    def predict(self, obs, deterministic=True):
        obs = np.asarray(obs, dtype=np.float32)
        batched = (obs.ndim == 2)
        if not batched:
            obs = obs[None, :]

        actions = np.zeros((obs.shape[0], 6), dtype=np.float32)
        for i, o in enumerate(obs):
            actions[i] = self._policy(o)

        actions = np.clip(actions, self.action_space.low, self.action_space.high)
        return (actions if batched else actions[0]), None

    def _policy(self, o):
        x = self._denorm(o)

        # -------- 1) mode：电机冷却 --------
        front_cool = (x["Tm_f"] > self.Tm_cool_on)
        rear_cool  = (x["Tm_r"] > self.Tm_cool_on)

        if front_cool and rear_cool:
            mode = 4
        elif front_cool:
            mode = 2
        elif rear_cool:
            mode = 3
        else:
            mode = 1

        # -------- 2) 空调：按 Tb 决定 Tin_batt 目标（不额外叠加电机需求）--------
        Tb = x["Tb"]
        Tin_batt = x["Tin_batt"]

        if Tb > 40.0:
            Tin_target = 15.0
        elif Tb > 35.0:
            Tin_target = 20.0
        elif Tb > 25.0:
            Tin_target = None  # 无操作
        else:
            Tin_target = None  # 无操作

        if Tin_target is None:
            Q_hp_cmd = 0.0
        else:
            e = Tin_target - Tin_batt
            if abs(e) < self.deadband:
                e = 0.0
            # e<0 => 需要制冷 => Q_hp_cmd<0
            Q_hp_cmd = self.Kp_cool * e
            Q_hp_cmd = float(np.clip(Q_hp_cmd, -8000.0, 0.0))

        # PTC 高温不需要
        P_ptc_cmd = 0.0

        # -------- 3) 流量：恒最大 --------
        Vdot_Lmin = 12.0

        # -------- 4) 扭矩分配 --------
        is_brake = self._is_brake(x)
        alpha_f = 0.55 if is_brake else 0.40

        # -------- 输出动作 [-1,1] --------
        a = np.zeros(6, dtype=np.float32)
        a[0] = self.enc_P_ptc(P_ptc_cmd)
        a[1] = self.enc_Q_hp(Q_hp_cmd)        # 负值制冷
        a[2] = self.enc_mode(mode)
        a[3] = self.enc_Vdot_Lmin(Vdot_Lmin)
        a[4] = a[5] = self.enc_alpha_f(alpha_f)  # same share for driving and braking (first-round expert)
        return a

class LowTempHeatPumpFirstRule(LowTempExpertFullAligned):
    """Round-4 reference rule (low temperature only, evaluation only, never tuned): the original expert's loop mode,
    flow, heating condition (Tb <= 5 C), tiers and target battery-inlet water temperature (20 / 15 / 10 C) and
    torque shares, but the heat is requested as one demand that the heat pump covers first:
        demand = clip(1000 + 600 x (target - Tin_batt), 0, 8000) W   (dead band 0.5 C -> 1000 W)
        heat pump command = min(demand, 4500) W,  PTC = clip(demand - 4500, 0, 3000) W.
    """

    HP_FIRST_W = 4500.0

    def _policy(self, o):
        a = super()._policy(o)
        x = self._denorm(o)
        Tb, Tin_batt = x["Tb"], x["Tin_batt"]
        if Tb <= -15.0:
            target = 20.0
        elif Tb <= -10.0:
            target = 15.0
        elif Tb <= 5.0:
            target = 10.0
        else:
            target = None
        demand = 0.0
        if target is not None:
            e = target - Tin_batt
            if abs(e) < self.deadband:
                e = 0.0
            demand = float(np.clip(1000.0 + 600.0 * e, 0.0, 8000.0))
        a[0] = self.enc_P_ptc(float(np.clip(demand - self.HP_FIRST_W, 0.0, 3000.0)))
        a[1] = self.enc_Q_hp(min(demand, self.HP_FIRST_W))
        return a


EXPERTS.update(low=LowTempExpertFullAligned, high=HighTempExpertFullAligned)
REFERENCE_RULES = {"low": LowTempHeatPumpFirstRule}
