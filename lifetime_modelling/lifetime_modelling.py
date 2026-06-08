import scipy.stats as scistats
import numpy as np
import matplotlib.pyplot as plt

def generate_lifetime_dist(mean_lifetime, wearout_time, wearout_width):
    """
    Generates a model board lifetime distribution which combines an
    exponentially decaying lifetime (constant failure rate) with a
    Gaussian wearout time (the expected time after which boards begin
    to systematically fail).
    The resulting PDF of the distribution is not differentiable at the
    wearout time, because the expoential decay contribution is suddenly
    removed at that time.
    The integral of the Gaussian component is the integral of the
    exponential component above the wearout time.

    Parameters
    ----------
    mean_lifetime : float
        The expected time to failure for the constant failure rate
        component of the lifetime. Equivalent to the scale parameter
        (1/rate parameter) of an exponential decay.
    wearout_time : float
        The time at which boards are expected to systematically wear
        out, modelled by a Gaussian centered at this value.
    wearout_width : float
        The timescal overwhich boards systematically wearout. This is
        the width (standard deviation) of the Gaussian wearout model.
    
    Returns
    -------
    scipy.stats.rv_continous
        An `rv_continuous` instance with a pdf and cdf modelling one
        board's lifetime based on the supplied arguments.
    """
    dist = scistats.rv_continuous()
    lifetime_norm = scistats.expon(scale=mean_lifetime).cdf(wearout_time)
    expon_dist = scistats.expon(scale=mean_lifetime)
    norm_dist = scistats.norm(wearout_time, wearout_width)
    def pdf_func(x):
        expon_component = np.where(x < wearout_time, expon_dist.pdf(x), 0)
        wearout_component = norm_dist.pdf(x) * (1-lifetime_norm)
        return expon_component + wearout_component
    
    def cdf_func(x):
        expon_component = np.clip(expon_dist.cdf(x), 0, lifetime_norm)
        wearout_component = norm_dist.cdf(x) * (1-lifetime_norm)
        return expon_component + wearout_component
    dist._pdf = pdf_func
    dist._cdf = cdf_func
    return dist

def trunc_conv(arr1, arr2):
    """
    A convolution function that only convolves up to the size of the
    input arrays. Useful when using probability distribution where some
    criteria x > a are always discarded.

    For continuous distributions, create a probability probability mass
    function by creating an array of equally spaced points starting
    from 0, and multiplying the probability from a PDF at each point by
    the step size.

    Parameters
    ----------
    arr1 : numpy.ndarray
        Array of parameters to convolve (i.e. a probability mass
        function).
    arr2 : numpy.ndarray
        The second array to convolve. Must have the same dimensions of
        the first array along the first axis.

    Returns
    -------
    numpy.ndarray
        Convolved array.
    """
    # Requires arrays to have the same shape
    full_arr = arr1[:, np.newaxis, ...] * arr2
    for i in range(arr2.shape[0]):
        full_arr[:, i] = np.roll(full_arr[:, i], i)
    return np.sum(np.tril(full_arr), axis=1)

def p_survive_given_spare_count(
        lifetime_dist, max_spares, lifetime, step_size = 1e-2):
    """
    Finds the probability that n or fewer boards will fail within a
    lifetime, given the individual board `lifetime_dist`, for n from 0
    up to `max_spares`.
    
    Parameters
    ----------
    lifetime_dist : scipy.stats.rv_continuous
        A continuous distribution modelling the lifetime distribution
        of one board.
    max_spares : int
        The maximum number of spares to be computed. Each spare adds an
        additional convolution, which is the main performance
        bottleneck.
    lifetime : float
        The lifetime point that defines failure or survival.
    step_size : float, optional
        The size of the computational steps to use when converting the
        PDF into a PMF. Smaller size means faster computation at the
        cost of less accuracy. Default is 1e-2.

    Returns
    -------
    numpy.ndarray
        An array of size `(max_spares+1,)` such that the value at index
        `i` is the probability that one board survives until
        `lifetime`, given it is allowed `i` replacements.
    """
    conv_space = np.arange(0, lifetime, step_size)+(step_size/2)
    p_failure_at_n_spares = np.zeros(max_spares+1)
    dist_pmf = lifetime_dist.pdf(conv_space) * step_size
    # Can get outside [0,1] due to step_size
    pmf_norm = dist_pmf.sum()
    if pmf_norm > 1:
        dist_pmf = dist_pmf/pmf_norm
    cum_pmf = dist_pmf
    p_failure_at_n_spares[0] = np.sum(cum_pmf)
    for i in range(max_spares):
        cum_pmf = trunc_conv(cum_pmf, dist_pmf)
        p_failure_at_n_spares[i+1] = np.sum(cum_pmf)
    # P(survive <= n) = 1 - P(fail at n)
    # P(Fail at n) = P(survive <=n) - P(survive < n)
    p_survive_n_or_fewer = 1 - p_failure_at_n_spares
    p_survive_n = p_survive_n_or_fewer
    p_survive_n[1:] -= p_survive_n_or_fewer[:-1]
    return p_survive_n

def p_board_passes_from_dist(
        lifetime_dist, n_devices, n_spares, full_time, step_size = 1e-2):
    """
    Find the probability that a collection of boards survives for
    `full_time`, given `n_devices` are active, and `n_spares` are
    available. This assumes that no waering out happens for any boards
    that are not in active use.

    Parameters
    ----------
    lifetime_dist : scipy.stats.rv_continuous
        Modelled distribution for the lifetime of an individual board.
    n_devives : int
        Number of devices that must be active at any given time.
    n_spares : int or numpy.ndarray
        The number of spares available for the device. If an array, the
        output will be array of the same size providing the result for
        each `n_spares` in the input array.
    full_time : float
        The total lifetime that the collection of boards must last to
        survive.
    step_size : float, optional
        The size of the computational steps to use when converting the
        PDF into a PMF. Smaller size means faster computation at the
        cost of less accuracy. Default is 1e-2.

    Returns
    -------
    float or numpy.ndarray
        Probability that the collection of boards survives for
        `full_time` given the number of active devices and spares. Will
        be an array matching `n_spares` if `n_spares` is an array,
        providing a probability for each entry of `n_spares`.
    """
    n_failures = np.arange(np.max(n_spares) + 1)
    board_survival_dist = p_survive_given_spare_count(
        lifetime_dist, np.max(n_spares), full_time, step_size=step_size)
    survive_with_n_devices = board_survival_dist
    for _ in range(n_devices - 1):
        # The convolution acts as teh probabililty of n_devices surviving,
        #   think (x_0 + x_1 + x_2 + ...)^N, where x_n is known.
        survive_with_n_devices = trunc_conv(survive_with_n_devices, board_survival_dist)
    cum_survive_with_devices = np.cumsum(survive_with_n_devices)
    # This works because index 0 is the chance with 0 spares, etc.
    return cum_survive_with_devices[n_spares]

def generate_passing_probabilities(
        exp_lifetime,
        board_lifetime_scan, wearout_time, wearout_width,
        max_spares, n_devices,
        return_hyper_params = False):
    """
    Generate the probaiblity of a board surviving for a range of
    possible mean times to failure, given the number of spares and
    active devices.
    
    Parameters
    ----------
    exp_lifetime : float
        The lifetime of the experiment to run (success means surviving
        at least this long).
    board_lifetime_scan : numpy.ndarray
        Array of mean times to failure that will be scanned over to
        produce the survival probabilities.
    wearout_time : float
        A static estiamte of teh time until systematic wearouts for
        each board (the MTTF may still vary).
    wearout_width : float
        A static estiamte for the width of teh systematic wearout
        distribution.
    max_spares : int
        The maximum number of spares that will be investigated.
        Results for each number less than this will be included toos.
    n_devices : int
        Number of devices that must be active at any given time.
    return_hyper_params : bool, optional
        If `True`, return an additional dictionary containing details
        of these arguments to allow them to be displayed when plotting.
    
    Returns
    -------
    numpy.ndarray
        Array of shape (len(`board_lifetime_scan`), `max_spares+1`)
        providing the survival probablity for each board MTTF (axis 0)
        given each spare count (axis 1)

    dict, optional
        Returned if `return_hyper_params` is `True`. Contains the
        arguments to this function to let them be included in a plot.
    """
    spares = np.arange(max_spares + 1)
    results = np.zeros((len(board_lifetime_scan), len(spares)))
    for i, lt in enumerate(board_lifetime_scan):
        dist = generate_lifetime_dist(lt, wearout_time, wearout_width)
        results[i] = p_board_passes_from_dist(
            dist, n_devices, spares, exp_lifetime)
    if return_hyper_params:
        hyper_params = {
            "n_devices": n_devices,
            "exp_lifetime": exp_lifetime,
            "wearout_time": wearout_time,
            "wearout_width": wearout_width}
        return results, hyper_params
    return results

def plot_results(
        board_lifetimes, results, confidence_levels,
        hyper_params = None,
        plotFname = "temp.pdf" ):
    """
    Create (and show) a contour plot of the minimum acceptable lifetime
    a board must have for `x` number of spares to survive given some
    confidence level.

    The plot is only shown, not currently set up to save - use a
    notebook.

    Parameters
    ----------
    board_lifetimes : numpy.ndarray
        The range of board lifetimes used to produce the probability
        results.
    results : numpy.ndarray
        Probability results as generated by
        `generate_passing_probabilities`.
    confidence_levels : list
        List-like object containing a series of confidence levels [0,1]
        for which contours should be produced.
    hyper_params : dict, optional
        Dictionary of hyperparameters used to produce the `results` by
        `generate_passing_probabilities`, which can be returned from
        that function using `return_hyper_params = True`. This will be
        displayed in the plot title. If not passed, not title will be
        displayed.
    """
    for c in confidence_levels:
        good_results = results >= c
        real_spares = []
        measured_lifetime = []
        for s in range(results.shape[1]):
            valid_lifetimes = board_lifetimes[good_results[:, s]]
            if len(valid_lifetimes) > 0:
                real_spares.append(s)
                measured_lifetime.append(np.min(valid_lifetimes))
        plt.plot(np.array(real_spares), np.array(measured_lifetime),
                 label=f"{c*100:.0f}%")
    plt.legend()
    plt.xlabel("Number of spares")
    plt.ylabel("Minimum module MTTF / year")
    plt.xticks(np.arange(0, results.shape[1]+1, 2))
    plt.ylim(0)
    plt.grid(True)
    if hyper_params is not None:
        plt.title(f'{hyper_params["n_devices"]} modules active, '
                 + f'{hyper_params["exp_lifetime"]}y operation time, '
                 + f'{hyper_params["wearout_time"]}y wearout time, '
                 + f'{hyper_params["wearout_width"]}y wearout width')
    plt.savefig(plotFname, format="pdf")  
    return plt.show()
