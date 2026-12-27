import matplotlib.pyplot as plt
import pytest

from hepkit.plotting import create_multiplot_layout, figure_context, get_color_palette


def test_figure_context_saves_and_closes(tmp_path):
    with figure_context("plot", prefix="v1_", folder=tmp_path / "new", format="pdf") as (fig, _):
        pass
    assert (tmp_path / "new" / "v1_plot.pdf").exists()
    assert not plt.fignum_exists(fig.number)


def test_figure_context_unsaved_stays_open():
    with figure_context("plot", save=False) as (fig, _):
        pass
    assert plt.fignum_exists(fig.number)
    plt.close(fig)


def test_figure_context_does_not_save_on_error(tmp_path):
    with pytest.raises(RuntimeError), figure_context("plot", folder=tmp_path) as (fig, _):
        raise RuntimeError
    assert not list(tmp_path.iterdir())
    assert not plt.fignum_exists(fig.number)


@pytest.mark.parametrize("n_plots", [1, 2, 3, 4, 5, 7])
def test_create_multiplot_layout(n_plots):
    fig, axes = create_multiplot_layout(n_plots)
    assert len(axes) == n_plots
    assert sum(ax.get_visible() for ax in fig.axes) == n_plots
    plt.close(fig)


def test_get_color_palette():
    assert len(set(get_color_palette("physics", 12))) == 12
    assert len(get_color_palette(n_colors=30)) == 30
    with pytest.raises(ValueError, match="Unknown palette"):
        get_color_palette("nope")
