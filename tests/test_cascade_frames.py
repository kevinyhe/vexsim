"""The cascade robot on the 55 W drive and on frames of other sizes and
weights: where its parts sit, what it weighs, and that it still drives."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vexsim import Simulator, cascade, presets
from vexsim.override import OverrideWorld
from vexsim.sim import SimConfig
from vexsim.units import INCH, LB

CLEAR_OF_EVERYTHING = (-40.0 * INCH, -12.0 * INCH, 0.0)


def masses_by_name(chassis):
    return {mass.name: mass for mass in cascade.placed_masses(chassis)}


def driven_world(chassis, seconds=1.0, volts=12.0):
    sim = Simulator(chassis, config=SimConfig(log_every=0))
    sim.set_pose(*CLEAR_OF_EVERYTHING)
    world = OverrideWorld(sim, objects=False, robot=cascade.CascadeRobot())
    for motor in chassis.motors:
        motor.set_voltage(volts)
    for _ in range(round(seconds * 1000)):
        world.step(0.001)
    return world


class TestTheOwnersFrame(unittest.TestCase):
    def test_the_drive_parts_sit_where_they_were_laid_out(self):
        masses = masses_by_name(presets.override_cascade())
        self.assertEqual(masses["drive motor front left"].center, (4.0, 4.3, 1.8))
        self.assertEqual(masses["drive motor back right"].center, (-4.0, -4.3, 1.8))
        self.assertEqual(masses["drive gears front right"].center, (5.25, -4.9, 1.6))
        self.assertEqual(masses["drive motor front left"].kg, 0.155)
        self.assertEqual(len([name for name in masses if name.startswith("drive motor")]), 4)

    def test_the_frame_is_laid_out_as_before(self):
        chassis = presets.override_cascade()
        self.assertEqual(cascade.frame_rails(chassis),
                         [("frame side left", 0.3, (0.0, 5.75, 1.4), (7.5, 0.5, 1.0)),
                          ("frame side right", 0.3, (0.0, -5.75, 1.4), (7.5, 0.5, 1.0)),
                          ("frame back", 0.2, (-7.0, 0.0, 1.4), (0.5, 5.25, 1.0)),
                          ("frame front left", 0.1, (5.0, 5.0, 1.4), (2.5, 1.25, 1.0)),
                          ("frame front right", 0.1, (5.0, -5.0, 1.4), (2.5, 1.25, 1.0))])
        self.assertEqual(cascade.frame_deck(chassis), ("frame deck", (-2.0, 0.0, 4.9), (5.5, 5.25, 0.1)))

    def test_no_part_moves_on_the_owners_frame(self):
        chassis = presets.override_cascade()
        self.assertEqual(cascade.frame_growth(chassis), (0.0, 0.0))
        placed = masses_by_name(chassis)
        for mass in cascade.MASSES:
            self.assertEqual(placed[mass.name].center, mass.center)
        self.assertEqual(cascade.drum_forward(chassis), cascade.DRUM_AT[0])


class TestFiftyFiveWattCascadeDrive(unittest.TestCase):
    def test_it_is_four_11w_and_two_5_5w_motors_on_six_wheels(self):
        chassis = presets.override_cascade_55w()
        self.assertEqual([[motor.spec.name for motor in unit.motors] for unit in chassis.left_units()],
                         [["V5 11W"], ["V5 5.5W"], ["V5 11W"]])
        self.assertEqual(sum(motor.spec.peak_power_rating for motor in chassis.motors), 55.0)
        self.assertEqual(len(chassis.driven_units()), 6)

    def test_every_wheel_is_a_2_75_in_omni_at_450_rpm(self):
        for unit in presets.override_cascade_55w().driven_units():
            self.assertAlmostEqual(2.0 * unit.radius / INCH, 2.75, places=6)
            self.assertAlmostEqual(unit.free_speed * 60 / (2 * math.pi), 450.0, places=6)

    def test_it_keeps_the_owners_frame_weight_and_tracking_wheel(self):
        owners, mixed = presets.override_cascade(), presets.override_cascade_55w()
        self.assertEqual((mixed.length, mixed.width, mixed.mass, mixed.cg_height),
                         (owners.length, owners.width, owners.mass, owners.cg_height))
        self.assertEqual(mixed.track_width, owners.track_width)
        self.assertEqual([unit.name for unit in mixed.wheel_units if not unit.driven], ["track_perp"])

    def test_each_middle_wheel_has_a_5_5w_motor_beside_it(self):
        masses = masses_by_name(presets.override_cascade_55w())
        self.assertEqual(masses["drive motor middle left"].center, (0.0, 4.3, 1.8))
        self.assertEqual(masses["drive motor middle right"].kg, 0.11)
        self.assertEqual(masses["drive motor front left"].center, (4.0, 4.3, 1.8))

    def test_it_drives_straight_to_the_four_motor_drives_top_speed(self):
        world = driven_world(presets.override_cascade_55w())
        state = world.sim.state
        self.assertAlmostEqual(state.speed / INCH, 64.4, delta=1.0)
        self.assertLess(abs(math.degrees(state.theta)), 1.0)
        self.assertAlmostEqual(float(world.model.body_subtreemass[world.drive.body]), 14.0 * LB, places=3)


class TestOtherFrames(unittest.TestCase):
    def test_the_lift_keeps_its_distance_from_the_front_and_the_rest_from_the_back(self):
        owners = masses_by_name(presets.override_cascade())
        longer = masses_by_name(presets.override_cascade(length_in=17.0))
        self.assertAlmostEqual(longer["lift motor left"].center[0], owners["lift motor left"].center[0] + 1.0)
        self.assertAlmostEqual(longer["fixed stage left"].center[0], owners["fixed stage left"].center[0] + 1.0)
        self.assertAlmostEqual(longer["battery"].center[0], owners["battery"].center[0] - 1.0)
        self.assertAlmostEqual(longer["roller post left"].center[0], owners["roller post left"].center[0] - 1.0)
        self.assertAlmostEqual(cascade.drum_forward(presets.override_cascade(length_in=17.0)),
                               cascade.DRUM_AT[0] + 1.0)

    def test_the_wheels_and_the_roller_follow_the_sides(self):
        wide = presets.override_cascade(width_in=14.5)
        self.assertAlmostEqual(wide.track_width / INCH, 13.5)
        masses = masses_by_name(wide)
        self.assertAlmostEqual(masses["drive motor front left"].center[1], 5.3)
        self.assertAlmostEqual(masses["roller post right"].center[1], -5.5)
        self.assertAlmostEqual(masses["battery"].center[1], 0.0)
        robot = cascade.CascadeRobot()
        rollers = [c.part for c in robot.components(wide) if c.part.name == "roller"]
        self.assertAlmostEqual(max(part.left for part in rollers) / INCH, 7.0)
        posts = [c.part for c in robot.components(wide) if c.part.name == "roller post"]
        self.assertAlmostEqual(max(part.left for part in posts) / INCH, 5.75)

    def test_the_claw_and_the_roller_keep_their_distance_from_the_ends(self):
        robot = cascade.CascadeRobot()
        for length_in in (12.0, 15.0, 18.0):
            chassis = presets.override_cascade(length_in=length_in)
            self.assertAlmostEqual(robot.claw_forward(chassis) / INCH,
                                   length_in / 2.0 - cascade.GEOMETRY.bite_seat_back)
            self.assertAlmostEqual(robot.roller_axle(chassis).forward / INCH,
                                   -length_in / 2.0 + cascade.GEOMETRY.roller_axle_in_from_back)
            self.assertAlmostEqual(chassis.wheel_base / INCH, length_in - 4.5)

    def test_a_heavier_robot_has_a_lower_cg_and_a_lighter_one_a_higher(self):
        self.assertAlmostEqual(presets.override_cascade().cg_height / INCH, 3.5)
        self.assertLess(presets.override_cascade(mass_lb=20.0).cg_height / INCH, 3.1)
        self.assertGreater(presets.override_cascade(mass_lb=11.0).cg_height / INCH, 3.9)

    def test_other_sizes_and_weights_build_weigh_what_was_asked_and_drive_straight(self):
        for make, length_in, width_in, mass_lb in ((presets.override_cascade_55w, 12.0, 11.0, 11.0),
                                                   (presets.override_cascade_55w, 17.0, 16.0, 20.0),
                                                   (presets.override_cascade, 13.0, 14.0, 12.0)):
            with self.subTest(length_in=length_in, width_in=width_in, mass_lb=mass_lb):
                world = driven_world(make(length_in=length_in, width_in=width_in, mass_lb=mass_lb))
                self.assertAlmostEqual(float(world.model.body_subtreemass[world.drive.body]), mass_lb * LB, places=3)
                length, width, _ = (value / INCH for value in world.robot.extent(world.sim.chassis))
                self.assertAlmostEqual(length, length_in + 0.75, places=2)
                self.assertAlmostEqual(width, width_in, places=2)
                self.assertGreater(world.sim.state.speed / INCH, 60.0)
                self.assertLess(abs(math.degrees(world.sim.state.theta)), 1.0)

    def test_a_frame_too_small_for_the_bite_lift_and_roller_is_refused(self):
        robot = cascade.CascadeRobot()
        shortest, narrowest = robot.smallest_frame()
        self.assertAlmostEqual(shortest, 11.68, places=2)
        self.assertAlmostEqual(narrowest, 11.0, places=2)
        for options in (dict(length_in=11.0), dict(width_in=10.5)):
            with self.assertRaisesRegex(ValueError, "too small for the cascade robot"):
                robot.components(presets.override_cascade(**options))
        robot.components(presets.override_cascade(length_in=12.0, width_in=11.0))

    def test_a_drive_with_one_or_four_wheels_a_side_is_refused(self):
        chassis = presets.five_five_watt()
        for unit in chassis.left_units()[1:] + chassis.right_units()[1:]:
            unit.motors = []
        with self.assertRaisesRegex(ValueError, "1 driven wheels a side"):
            cascade.drive_masses(chassis)


if __name__ == "__main__":
    unittest.main()
