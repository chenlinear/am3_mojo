from am3_mojo.physics.gamma_gamma.common import GGCoef


def lepton_coef(mu: Float64, eps: Float64) -> GGCoef:
    """The coefficients are Landau & Lifshitz eq. 88.13 times v^2."""
    var f = 3.0 * mu * mu / eps
    return GGCoef(
        -f, 0.0, 0.0, 0.0, 0.0, 2.0 * f * (1.0 + eps), -2.0 * f * eps * eps
    )
