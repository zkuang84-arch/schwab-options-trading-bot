import numpy as np
import scipy.stats as si
import scipy.special
import numba

_MAX_BINOMIAL_STEPS = 5000
_MAX_MERTON_EXPECTED_JUMPS = 1000

@numba.jit(nopython=True)
def _compiled_binomial_tree(S, K, r, dt, u, d, p, steps, is_call, is_american=True):
    asset_prices = np.zeros(steps + 1)
    for i in range(steps + 1):
        asset_prices[i] = S * (u ** (steps - i)) * (d ** i)

    option_values = np.zeros(steps + 1)
    for i in range(steps + 1):
        if is_call:
            option_values[i] = max(0.0, asset_prices[i] - K)
        else:
            option_values[i] = max(0.0, K - asset_prices[i])

    discount = np.exp(-r * dt)
    
    for j in range(steps - 1, -1, -1):
        for i in range(j + 1):
            option_values[i] = discount * (p * option_values[i] + (1 - p) * option_values[i + 1])
            if is_american:
                asset_prices[i] *= d
                if is_call:
                    early_exercise = max(0.0, asset_prices[i] - K)
                else:
                    early_exercise = max(0.0, K - asset_prices[i])
                option_values[i] = max(option_values[i], early_exercise)

    return option_values[0]


class PricingModels:
    def __init__(self, S, K, T, r, sigma, q=0.0):
        """
        Parameters:
        S (float): Current underlying stock price
        K (float): Strike price
        T (float): Time to expiration in years
        r (float): Risk-free interest rate
        sigma (float): Implied volatility
        q (float): Continuous dividend yield (default 0.0)
        """
        if S <= 0 or K <= 0:
            raise ValueError("S and K must be positive.")
        if T < 0:
            raise ValueError("T cannot be negative.")
            
        self.S = float(S)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.q = float(q)
        # Floor volatility to 0.1% to prevent numerical explosion in binomial trees
        self.sigma = max(0.001, float(sigma))

    def _black_scholes_core(self, S, K, T, r, sigma, option_type='call', q=0.0):
        """Internal Black-Scholes used as a building block for analytical options pricing."""
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")
        if T <= 0:
            return max(0.0, S - K) if option_type == 'call' else max(0.0, K - S)

        # Generalized Black-Scholes (Merton 1973) with continuous dividend yield q
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            return (S * np.exp(-q * T) * si.norm.cdf(d1, 0.0, 1.0) - K * np.exp(-r * T) * si.norm.cdf(d2, 0.0, 1.0))
        else:
            return (K * np.exp(-r * T) * si.norm.cdf(-d2, 0.0, 1.0) - S * np.exp(-q * T) * si.norm.cdf(-d1, 0.0, 1.0))

    def merton_jump_diffusion(self, option_type='call', m=0, v=0.3, lam=0.5, q=None):
        """
        Prices options accounting for sudden jumps/crashes (e.g. earnings gaps)
        using Merton's (1976) Jump-Diffusion analytical solution.
        m: mean of log jump size ln(Y) ~ N(m, v^2)
        v: standard deviation of log jump size
        lam: jump intensity (expected jumps per year)
        The expected jump count per option term is limited to 1000 for numerical stability.
        """
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")
        if not np.isfinite(m) or not np.isfinite(v) or not np.isfinite(lam) or v < 0.0 or lam < 0.0:
            raise ValueError("m, v, and lam must be finite; v and lam must be non-negative")
        q_val = self.q if q is None else float(q)
        if self.T <= 0:
            return max(0.0, self.S - self.K) if option_type == 'call' else max(0.0, self.K - self.S)

        # Expected percentage jump in stock price: kappa = E[Y - 1] = exp(m + v^2 / 2) - 1
        kappa = np.exp(m + 0.5 * (v ** 2)) - 1.0
        # Risk-neutral jump intensity: lambda' = lambda * (1 + kappa) = lambda * exp(m + v^2 / 2)
        lam_prime = lam * (1.0 + kappa)
        theta = lam_prime * self.T
        if not np.isfinite(theta) or theta > _MAX_MERTON_EXPECTED_JUMPS:
            raise ValueError(
                f"Merton expected jump count must not exceed {_MAX_MERTON_EXPECTED_JUMPS}"
            )

        if theta <= 0.0:
            return float(self._black_scholes_core(self.S, self.K, self.T, self.r, self.sigma, option_type, q=q_val))

        # Dynamically compute truncation support using Poisson percent point function (PPF).
        # Capture 1 - 2e-15 of the probability mass within the supported intensity range.
        k_min = int(si.poisson.ppf(1e-15, theta))
        k_max = int(si.poisson.ppf(1.0 - 1e-15, theta))
        if k_max < k_min:
            k_max = k_min

        ks = np.arange(k_min, k_max + 1)
        weights = si.poisson.pmf(ks, theta)

        # Normalize weights over the truncated support to guarantee exact probability conservation
        total_weight = np.sum(weights)
        if total_weight > 0.0:
            weights = weights / total_weight

        # Vectorized conditional risk-free rate and volatility across jump counts
        r_k = self.r - lam * kappa + (ks * (m + 0.5 * (v ** 2))) / self.T
        sigma_k = np.sqrt(self.sigma ** 2 + (ks * (v ** 2)) / self.T)

        bs_prices = self._black_scholes_core(self.S, self.K, self.T, r_k, sigma_k, option_type, q=q_val)
        return float(np.sum(weights * bs_prices))

    def american_option_proxy(self, option_type='call', q=None):
        """
        Calculates the American option premium using the Bjerksund-Stensland (2002) closed-form approximation.
        """
        return self.bjerksund_stensland_2002(option_type, q=q)

    def bjerksund_stensland_2002(self, option_type='call', q=None):
        """
        Prices American options using the Bjerksund-Stensland (2002) closed-form approximation.
        q (float): Continuous dividend yield. Cost of carry b = r - q.
        """
        import math

        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")

        q_val = self.q if q is None else float(q)
        S = self.S
        K = self.K
        T = self.T
        r = self.r
        sigma = self.sigma
        b = r - q_val

        if T <= 0:
            return max(0.0, S - K) if option_type == 'call' else max(0.0, K - S)

        def _cbnd(a, b_val, rho):
            mean = np.array([0.0, 0.0])
            cov = np.array([[1.0, rho], [rho, 1.0]])
            return si.multivariate_normal.cdf(np.array([a, b_val]), mean=mean, cov=cov)

        def _phi(fs, t, gamma, h, i):
            d1 = -(math.log(fs / h) + (b + (gamma - 0.5) * (sigma ** 2)) * t) / (sigma * math.sqrt(t))
            d2 = d1 - 2 * math.log(i / fs) / (sigma * math.sqrt(t))
            lambda1 = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * (sigma ** 2))
            kappa = (2 * b) / (sigma ** 2) + (2 * gamma - 1)
            phi = math.exp(lambda1 * t) * (fs ** gamma) * (si.norm.cdf(d1) - ((i / fs) ** kappa) * si.norm.cdf(d2))
            return phi

        def _psi(fs, t2, gamma, h, i2, i1, t1):
            vsqrt_t1 = sigma * math.sqrt(t1)
            vsqrt_t2 = sigma * math.sqrt(t2)
            bgamma_t1 = (b + (gamma - 0.5) * (sigma ** 2)) * t1
            bgamma_t2 = (b + (gamma - 0.5) * (sigma ** 2)) * t2

            d1 = (math.log(fs / i1) + bgamma_t1) / vsqrt_t1
            d3 = (math.log(fs / i1) - bgamma_t1) / vsqrt_t1
            d2 = (math.log((i2 ** 2) / (fs * i1)) + bgamma_t1) / vsqrt_t1
            d4 = (math.log((i2 ** 2) / (fs * i1)) - bgamma_t1) / vsqrt_t1

            e1 = (math.log(fs / h) + bgamma_t2) / vsqrt_t2
            e2 = (math.log((i2 ** 2) / (fs * h)) + bgamma_t2) / vsqrt_t2
            e3 = (math.log((i1 ** 2) / (fs * h)) + bgamma_t2) / vsqrt_t2
            e4 = (math.log((fs * (i1 ** 2)) / (h * (i2 ** 2))) + bgamma_t2) / vsqrt_t2

            tau = math.sqrt(t1 / t2)
            lambda1 = (-r + gamma * b + 0.5 * gamma * (gamma - 1) * (sigma ** 2))
            kappa = (2 * b) / (sigma ** 2) + (2 * gamma - 1)

            psi = math.exp(lambda1 * t2) * (fs ** gamma) * (_cbnd(-d1, -e1, tau)
                                                            - ((i2 / fs) ** kappa) * _cbnd(-d2, -e2, tau)
                                                            - ((i1 / fs) ** kappa) * _cbnd(-d3, -e3, -tau)
                                                            + ((i1 / i2) ** kappa) * _cbnd(-d4, -e4, -tau))
            return psi

        # European pricing fallback using generalized Black-Scholes formula
        def _gbs_core(fs, x, t, r_val, b_val, vol, opt_type):
            d1 = (math.log(fs / x) + (b_val + 0.5 * vol ** 2) * t) / (vol * math.sqrt(t))
            d2 = d1 - vol * math.sqrt(t)
            if opt_type == 'call':
                return fs * math.exp((b_val - r_val) * t) * si.norm.cdf(d1) - x * math.exp(-r_val * t) * si.norm.cdf(d2)
            else:
                return x * math.exp(-r_val * t) * si.norm.cdf(-d2) - fs * math.exp((b_val - r_val) * t) * si.norm.cdf(-d1)

        e_value = _gbs_core(S, K, T, r, b, sigma, option_type)

        if option_type == 'call':
            if b >= r:
                return e_value

            v2 = sigma ** 2
            t1 = 0.5 * (math.sqrt(5) - 1) * T
            t2 = T

            beta_inside = ((b / v2 - 0.5) ** 2) + 2 * r / v2
            beta_inside = abs(beta_inside)
            beta = (0.5 - b / v2) + math.sqrt(beta_inside)
            b_infinity = (beta / (beta - 1)) * K
            b_zero = max(K, (r / (r - b)) * K)

            h1 = -(b * t1 + 2 * sigma * math.sqrt(t1)) * ((K ** 2) / ((b_infinity - b_zero) * b_zero))
            h2 = -(b * t2 + 2 * sigma * math.sqrt(t2)) * ((K ** 2) / ((b_infinity - b_zero) * b_zero))

            i1 = b_zero + (b_infinity - b_zero) * (1 - math.exp(h1))
            i2 = b_zero + (b_infinity - b_zero) * (1 - math.exp(h2))

            alpha1 = (i1 - K) * (i1 ** (-beta))
            alpha2 = (i2 - K) * (i2 ** (-beta))

            if S >= i2:
                value = S - K
            else:
                value = (alpha2 * (S ** beta)
                         - alpha2 * _phi(S, t1, beta, i2, i2)
                         + _phi(S, t1, 1, i2, i2)
                         - _phi(S, t1, 1, i1, i2)
                         - K * _phi(S, t1, 0, i2, i2)
                         + K * _phi(S, t1, 0, i1, i2)
                         + alpha1 * _phi(S, t1, beta, i1, i2)
                         - alpha1 * _psi(S, t2, beta, i1, i2, i1, t1)
                         + _psi(S, t2, 1, i1, i2, i1, t1)
                         - _psi(S, t2, 1, K, i2, i1, t1)
                         - K * _psi(S, t2, 0, i1, i2, i1, t1)
                         + K * _psi(S, t2, 0, K, i2, i1, t1))
            return max(value, e_value)
        else:
            # Put option transformation
            transformed_model = PricingModels(S=K, K=S, T=T, r=r-b, sigma=sigma)
            return transformed_model.bjerksund_stensland_2002(option_type='call', q=r)

    def binomial_tree(self, option_type='call', steps=200, q=None, exercise_style='american'):
        """
        Calculates the price of an option using a compiled Cox-Ross-Rubinstein (CRR) Binomial Tree.
        Parameters:
          option_type (str): 'call' or 'put' (case-insensitive)
          steps (int): Number of time steps (1 to 5000)
          q (float, optional): Continuous dividend yield (defaults to self.q or 0.0)
          exercise_style (str): 'american' (default) or 'european'
        """
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")

        exercise_style = str(exercise_style).lower().strip()
        if exercise_style not in ('american', 'european'):
            raise ValueError(f"Invalid exercise_style: '{exercise_style}'. Must be 'american' or 'european'.")

        if not isinstance(steps, (int, np.integer)) or isinstance(steps, (bool, np.bool_)):
            raise ValueError(f"steps must be an integer >= 1, got {steps}")
        if steps < 1:
            raise ValueError(f"steps must be an integer >= 1, got {steps}")
        steps = int(steps)
        if steps > _MAX_BINOMIAL_STEPS:
            raise ValueError(f"steps cannot exceed {_MAX_BINOMIAL_STEPS}, got {steps}")

        q_val = self.q if q is None else float(q)
        is_call = (option_type == 'call')
        is_american = (exercise_style == 'american')

        if self.T <= 0:
            return max(0.0, self.S - self.K) if is_call else max(0.0, self.K - self.S)

        # Ensure no-arbitrage condition: d < exp((r - q)*dt) < u.
        # When |r - q| * sqrt(dt) >= sigma, the probability falls outside (0, 1).
        # Dynamically adjust steps to preserve strictly valid risk-neutral probabilities.
        drift = self.r - q_val
        if abs(drift) > 0.0 and self.sigma > 0.0:
            required_steps = self.T * (drift ** 2) / (self.sigma ** 2)
            if not np.isfinite(required_steps) or required_steps >= _MAX_BINOMIAL_STEPS:
                raise ValueError(
                    f"No-arbitrage requires more than {_MAX_BINOMIAL_STEPS} steps for these parameters"
                )
            min_arb_steps = int(np.ceil(required_steps)) + 1
            if min_arb_steps > _MAX_BINOMIAL_STEPS:
                raise ValueError(
                    f"No-arbitrage requires more than {_MAX_BINOMIAL_STEPS} steps for these parameters"
                )
            steps = max(steps, min_arb_steps)

        dt = self.T / steps
        u = np.exp(self.sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (np.exp(drift * dt) - d) / (u - d)
        if not 0.0 < p < 1.0:
            raise ValueError(f"CRR risk-neutral probability must be strictly between 0 and 1, got {p}")

        return _compiled_binomial_tree(self.S, self.K, self.r, dt, u, d, p, steps, is_call, is_american)

    def ensemble_fair_value(self, option_type='call', include_jump=True):
        """
        Calculates an equal-weight ensemble of American proxy, CRR binomial, and
        Merton jump-diffusion prices. Set include_jump=False to omit the jump model.
        """
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")
        prices = [
            self.american_option_proxy(option_type),
            self.binomial_tree(option_type, steps=200, exercise_style='american')
        ]
        if include_jump:
            prices.append(self.merton_jump_diffusion(option_type, m=0, v=0.15, lam=0.2))
        return float(np.mean(prices))

    @staticmethod
    def calculate_volatility_edge(S, K, T, r, market_price, market_iv, realized_vol, option_type='call', q=0.0, include_jump=True):
        """
        Calculates the true statistical edge by comparing market option price / IV against
        the theoretical value derived from historical realized volatility (RV).
        Returns a dict with:
          - 'fair_value_rv': theoretical option price under realized volatility
          - 'iv_rv_spread': market_iv - realized_vol (negative means market IV is cheap/discounted)
          - 'price_discount_pct': (fair_value_rv - market_price) / fair_value_rv
        """
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")
        if T <= 0 or S <= 0 or K <= 0:
            return {'fair_value_rv': 0.0, 'iv_rv_spread': 0.0, 'price_discount_pct': 0.0}
            
        pm_rv = PricingModels(S=S, K=K, T=T, r=r, sigma=realized_vol, q=q)
        fv_rv = pm_rv.ensemble_fair_value(option_type, include_jump=include_jump)
        
        iv_rv_spread = market_iv - realized_vol
        price_discount = (fv_rv - market_price) / fv_rv if fv_rv > 0 else 0.0
        
        return {
            'fair_value_rv': fv_rv,
            'iv_rv_spread': iv_rv_spread,
            'price_discount_pct': price_discount
        }

    def calculate_greeks(self, option_type='call', dS_pct=0.001, dT_days=1.0, include_jump=True):
        """
        Calculates Delta, Gamma, and Theta numerically using finite differences 
        from the ensemble fair value, ensuring consistency between Greeks and pricing.
        Returns: (delta, gamma, theta)
        """
        option_type = str(option_type).lower().strip()
        if option_type not in ('call', 'put'):
            raise ValueError(f"Invalid option_type: '{option_type}'. Must be 'call' or 'put'.")
        if self.T <= 0:
            return 0.0, 0.0, 0.0
            
        dS = self.S * dS_pct
        dT = dT_days / 365.0
        
        base_price = self.ensemble_fair_value(option_type, include_jump=include_jump)
        
        # Delta and Gamma (bump stock price S)
        models_up = PricingModels(self.S + dS, self.K, self.T, self.r, self.sigma, q=self.q)
        price_up = models_up.ensemble_fair_value(option_type, include_jump=include_jump)
        
        models_down = PricingModels(self.S - dS, self.K, self.T, self.r, self.sigma, q=self.q)
        price_down = models_down.ensemble_fair_value(option_type, include_jump=include_jump)
        
        delta = (price_up - price_down) / (2 * dS)
        gamma = (price_up - 2 * base_price + price_down) / (dS ** 2)
        
        # Theta (bump time T down by 1 day)
        # Theta represents the dollar value decay as 1 day passes
        if self.T > dT:
            models_decay = PricingModels(self.S, self.K, self.T - dT, self.r, self.sigma, q=self.q)
            price_decay = models_decay.ensemble_fair_value(option_type, include_jump=include_jump)
            theta = price_decay - base_price
        else:
            theta = 0.0
            
        return delta, gamma, theta
